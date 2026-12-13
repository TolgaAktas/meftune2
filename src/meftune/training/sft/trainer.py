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
