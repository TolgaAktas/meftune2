"""Project entry point for TRL and late CE mask selection on cached documents."""

from meftune.vendor_trl.sft_trainer import DataCollatorForLanguageModeling, SFTTrainer


class PreparedCollator:
    def __init__(
        self, pad_token_id, *, assistant_only_loss=False, completion_only_loss=False
    ):
        self.upstream = DataCollatorForLanguageModeling(pad_token_id=pad_token_id)
        self.assistant_only_loss = assistant_only_loss
        self.completion_only_loss = completion_only_loss

    def __call__(self, examples):
        documents = []
        for row in examples:
            ids = row["input_ids"]
            labels = list(row["labels"] if row.get("labels") is not None else ids)
            if len(labels) != len(ids):
                raise ValueError("Label length differs from the document")
            if self.assistant_only_loss:
                mask = row.get("assistant_masks")
                if not mask or len(mask) != len(ids) or not any(mask):
                    raise ValueError(
                        f"No aligned assistant mask for {row['sample_id']}"
                    )
                labels = [
                    label if active else -100
                    for label, active in zip(labels, mask, strict=True)
                ]
            if self.completion_only_loss:
                end = row["completion_start"]
                if not 0 <= end <= len(ids):
                    raise ValueError("Invalid prompt/completion boundary")
                labels[:end] = [-100] * end
            documents.append({"input_ids": ids, "labels": labels})
        return self.upstream(documents)


class ProjectSFTTrainer(SFTTrainer):
    """The pin supplies the complete upstream optimizer, scheduler, callbacks and save path."""

    @classmethod
    def for_prepared(cls, model, dataset, tokenizer, args, **kwargs):
        """Select CE scope using cached boundaries, with TRL owning batching and updates."""
        if args.packing or args.padding_free:
            raise ValueError(
                "Prepared documents currently use length-bucketed independent sequences"
            )
        args.dataset_kwargs = {
            **(args.dataset_kwargs or {}),
            "skip_prepare_dataset": True,
        }
        args.remove_unused_columns = False
        collator = PreparedCollator(
            tokenizer.pad_token_id,
            assistant_only_loss=args.assistant_only_loss,
            completion_only_loss=args.completion_only_loss,
        )
        return cls(
            model=model,
            train_dataset=dataset,
            processing_class=tokenizer,
            args=args,
            data_collator=collator,
            **kwargs,
        )


class ResearchCollator(PreparedCollator):
    def __init__(self, tokenizer, objective, eos_ids, **kwargs):
        from meftune.objectives.masks import special_ids

        super().__init__(tokenizer.pad_token_id, **kwargs)
        self.objective = objective
        self.special = special_ids(
            tokenizer, objective.noise.exclude_special_tokens, eos_ids=eos_ids
        )

    def __call__(self, examples):
        import torch

        from meftune.objectives.masks import selectors

        batch = super().__call__(examples)
        ids = batch["input_ids"]
        valid = batch["attention_mask"].bool()
        assistant = torch.zeros_like(valid)
        controls = torch.zeros_like(valid)
        for i, r in enumerate(examples):
            if r.get("assistant_masks") is not None:
                assistant[i, : len(r["input_ids"])] = torch.tensor(
                    r["assistant_masks"], dtype=torch.bool
                )
            elif any(
                selector.tokens in ("assistant", "prompt")
                for selector in (
                    self.objective.supervision,
                    self.objective.noise,
                    self.objective.tying,
                )
            ):
                raise ValueError(f"No aligned assistant region for {r['sample_id']}")
            for span in r["spans"]:
                if span["section"] == "control":
                    controls[i, span["start"] : span["end"]] = True
        masks = selectors(
            ids,
            batch["labels"],
            torch.where(valid, 0, -1),
            assistant,
            controls,
            self.objective,
            self.special,
        )
        if "meftune_ordinal" in examples[0]:
            batch["meftune_ordinals"] = [row["meftune_ordinal"] for row in examples]
        batch.update(
            targets=masks.targets,
            tie_mask=masks.tie,
            noise_mask=masks.noise,
            sample_ids=[r["sample_id"] for r in examples],
            lengths=[len(r["input_ids"]) for r in examples],
        )
        return batch


class ObjectiveSFTTrainer(ProjectSFTTrainer):
    def __init__(self, *args, objective, chunk_size=128, **kwargs):
        from meftune.objectives.objective import bind_objective

        super().__init__(*args, **kwargs)
        if self.args.neftune_noise_alpha is not None:
            raise ValueError(
                "Use the project noise configuration to select a single perturbation hook"
            )
        self.objective = objective
        self.model_accepts_loss_kwargs = True
        generation_eos = self.model.generation_config.eos_token_id
        eos_ids = (
            [generation_eos]
            if isinstance(generation_eos, int)
            else generation_eos or []
        )
        self.data_collator = ResearchCollator(
            self._tokenizer,
            objective,
            eos_ids,
            assistant_only_loss=self.args.assistant_only_loss,
            completion_only_loss=self.completion_only_loss,
        )
        self.head_chunk_rows = chunk_size
        bind_objective(
            self.model, objective, chunk_size=chunk_size, seed=self.args.seed
        )

    def get_train_dataloader(self):
        from accelerate.data_loader import BatchSamplerShard
        from meftune.training.sft.batching import ExactTailBatches

        loader = super().get_train_dataloader()
        shard = loader.batch_sampler
        if (isinstance(shard, BatchSamplerShard) and not shard.split_batches and not shard.drop_last
                and self.args.train_sampling_strategy == "sequential"):
            micro, world = shard.batch_size, shard.num_processes
            sampler = shard.batch_sampler.sampler
            n = len(sampler)
            if micro and micro > 1 and n >= world and n % (micro * world):
                shard.batch_sampler = ExactTailBatches(sampler, micro, world)
                shard.even_batches = False
        return loader

    def _get_num_items_in_batch(self, batch_samples, device):
        import torch

        counts = torch.zeros(2, device=device, dtype=torch.long)
        for i, batch in enumerate(batch_samples):
            batch["microbatch_index"] = i
            counts += torch.stack(
                ((batch["targets"] != -100).sum(), batch["tie_mask"].sum())
            ).to(device)
        return self.accelerator.reduce(counts, reduction="sum")

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        from meftune.objectives.noise import Document
        from meftune.objectives.tying import global_mean

        docs = []
        for i, (sample, length) in enumerate(
            zip(inputs["sample_ids"], inputs["lengths"], strict=True)
        ):
            if "meftune_ordinals" in inputs:
                occurrence = (2, int(self.state.epoch or 0), inputs["meftune_ordinals"][i])
            else:
                occurrence = (
                    self.state.global_step,
                    self.accelerator.process_index,
                    inputs.get("microbatch_index", 0),
                    i,
                )
            docs.append(Document(i, 0, int(length), sample, occurrence))
        if num_items_in_batch is None:
            num_items_in_batch = self._get_num_items_in_batch(
                [inputs], inputs["input_ids"].device
            )
        sums = model(meftune_batch={**inputs, "documents": docs})
        if getattr(self, "stage_metrics", None):
            self.stage_metrics.add(sums, inputs, self.objective.num_views)
        ce_n, tie_n = num_items_in_batch.tolist()
        dp = self.accelerator.num_processes
        loss = global_mean(sums[0], ce_n, data_parallel_size=dp)
        loss += self.objective.tying.weight * global_mean(
            sums[1], tie_n, data_parallel_size=dp
        )
        return (
            (loss, {"loss": loss, "term_sums": sums.detach()})
            if return_outputs
            else loss
        )

    def get_batch_samples(self, *args, **kwargs):
        from time import monotonic

        start = monotonic()
        batches = super().get_batch_samples(*args, **kwargs)
        if getattr(self, "stage_metrics", None):
            self.stage_metrics.seconds["data_wait"] += monotonic() - start
        return batches

    def training_step(self, *args, **kwargs):
        from time import monotonic

        import torch

        metrics = getattr(self, "stage_metrics", None)
        start = monotonic()
        events = None
        if metrics and self.args.device.type == "cuda":
            events = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            events[0].record()
        result = super().training_step(*args, **kwargs)
        if metrics:
            metrics.seconds["forward_backward"] += monotonic() - start
            if events:
                events[1].record()
                metrics.device_events.append(events)
        return result

    def _save_checkpoint(self, *args, **kwargs):
        from time import monotonic

        start = monotonic()
        result = super()._save_checkpoint(*args, **kwargs)
        if getattr(self, "checkpoint_handoff", None):
            self.accelerator.wait_for_everyone()
            if self.is_world_process_zero():
                self.checkpoint_handoff(self.state.global_step)
            self.accelerator.wait_for_everyone()
        if getattr(self, "stage_metrics", None):
            self.stage_metrics.seconds["checkpoint"] += monotonic() - start
        return result

    def log(self, logs, start_time=None):
        if getattr(self, "stage_metrics", None):
            self.stage_metrics.emit(self.state.global_step)
        super().log(logs, start_time)
