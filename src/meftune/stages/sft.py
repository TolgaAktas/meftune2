"""SFT stage entry point. The launcher supplies rank information through torchrun."""

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.checkpoints import CheckpointQueue, await_publication
from meftune.artifacts.manifest import ArtifactRef
from meftune.artifacts.store import digest, encoded, write_json
from meftune.orchestration.contracts import StageResult


def model_location(context, inputs):
    from hydra.utils import get_class

    from meftune.configuration.compose import adapter
    from meftune.configuration.schema import ModelConfig

    if recovery := getattr(context, "recovery", None):
        from meftune.artifacts.models import cache_model_artifact

        ref = ArtifactRef(**recovery["native"])
        location, _ = cache_model_artifact(
            ref,
            Path(context.allocation_attempt).parents[3] / ".cache/models",
            tokenizer_only=False,
            require_native=True,
        )
        return location, ref.digest, "sft_resume"
    if inputs.bindings.get("model"):
        cfg = adapter(inputs.bindings["model"][0]["settings"], ModelConfig, "model")
        model = get_class(cfg._target_)(cfg, context)
        attempt = Path(getattr(context, "allocation_attempt", None) or context.workspace)
        snapshot = model.resolve(attempt.parents[3] / ".cache/models")
        return snapshot.path, snapshot.digest, snapshot.capability
    (ref,) = inputs.artifacts["model"]
    return Path(ref.local_path), ref.digest, "portable"


def distributed_receipt(trainer, deployment, settings):
    engine = trainer.deepspeed
    if engine is None:
        raise RuntimeError("EC2 training started without a DeepSpeed engine")
    receipt = {
        "data_parallel_ranks": engine.dp_world_size,
        "zero_stage": int(engine.zero_optimization_stage()),
        "microbatch": engine.train_micro_batch_size_per_gpu(),
        "accumulation": engine.gradient_accumulation_steps(),
        "global_batch": engine.train_batch_size(),
        "attention_backend": trainer.model.config.get_text_config()._attn_implementation,
    }
    expected = {
        "data_parallel_ranks": deployment["gpus_per_node"],
        "zero_stage": trainer.args.hf_deepspeed_config.get_value("zero_optimization.stage", 0),
        "microbatch": trainer.args.per_device_train_batch_size,
        "accumulation": trainer.args.gradient_accumulation_steps,
        "global_batch": deployment["ec2"]["effective_batch_examples"],
        "attention_backend": settings.attention_backend,
    }
    if receipt != expected:
        raise RuntimeError(f"Distributed SFT settings differ: observed {receipt}, expected {expected}")
    return receipt


class SFTStageTrainer:
    def run(self, context, inputs):
        from time import monotonic

        import torch
        from datasets import Dataset
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )
        from trl import SFTConfig

        from meftune.studies.optimize import apply_recipe
        from meftune.training.sft.calibration import calibrate, validation_nll
        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        started = monotonic()
        cfg = context.stage
        if cfg.recipe_ref:
            apply_recipe(cfg)
        workspace = Path(context.workspace)
        location, parent, capability = model_location(context, inputs)
        native_resume = capability.endswith("_resume")
        (ref,) = inputs.artifacts["data"]
        dataset = Dataset.from_parquet(str(Path(ref.local_path) / "documents.parquet"))
        execution = getattr(context, "execution_profile", None)
        if execution or cfg.length_bucket_updates:
            # Stable across GPU placement, accumulation and native checkpoint replay.
            dataset = dataset.add_column("meftune_ordinal", range(len(dataset)))
        scratch_root = os.environ.get("MEFTUNE_CHECKPOINT_SCRATCH") if execution else None
        scratch = None
        if scratch_root:
            root = Path(scratch_root)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError("MEFTUNE_CHECKPOINT_SCRATCH must point to an available absolute directory")
            scratch = root / digest(encoded([context.run_id, context.stage_id, context.attempt_id]))
        options = {**cfg.sft_config, "output_dir": str((scratch or workspace) / "training")}
        args = SFTConfig(**options)
        if args.max_length and max(dataset["length"]) > args.max_length:
            raise ValueError("Prepared dataset contains a document exceeding the fit-stage length")
        if cfg.length_bucket_updates:
            from meftune.training.sft.batching import length_bucket_order

            if args.train_sampling_strategy != "sequential":
                raise ValueError("Windowed length bucketing requires sequential sampling")
            batch = args.world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps
            order = length_bucket_order(list(dataset["length"]), batch, cfg.length_bucket_updates, args.seed)
            dataset = dataset.select(order)
        metadata = AutoConfig.from_pretrained(location, local_files_only=True)
        model_cls = (
            AutoModelForImageTextToText
            if getattr(metadata, "vision_config", None) is not None
            else AutoModelForCausalLM
        )
        model = model_cls.from_pretrained(
            location,
            attn_implementation=cfg.attention_backend,
            dtype=torch.bfloat16 if args.bf16 else "auto",
            local_files_only=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        trainer = ObjectiveSFTTrainer.for_prepared(
            model,
            dataset,
            tokenizer,
            args,
            objective=cfg.objective,
            chunk_size=cfg.head_chunk_rows,
        )
        evaluation_only = cfg.checkpoints.get("final_eval_only", False)
        from meftune.training.sft.metrics import Metrics

        model_binding = next(iter(inputs.bindings.get("model", [])), {})
        model_settings = model_binding.get("settings") or cfg.artifact_model_config or {}
        trainer.stage_metrics = Metrics(trainer, context, cfg.tracking_project, cfg.wandb_enabled,
                                       model_source=model_settings.get("source", ""))
        dev = None
        if validation := inputs.artifacts.get("validation"):
            (val,) = validation
            dev = Dataset.from_parquet(str(Path(val.local_path) / "documents.parquet"))
        if cfg.convergence_every_steps:
            from meftune.training.sft.convergence import Convergence

            if dev is None:
                raise ValueError("SFT convergence tracking requires a prepared validation panel")
            trainer.add_callback(Convergence(trainer, dataset, dev, context))
        if cfg.gradient_ratio is not None:
            if native_resume:
                saved = json.loads((location / "meftune/stage_config.json").read_bytes())
                cfg.objective.tying.weight = saved["objective"]["tying"]["weight"]
            else:
                calibrated = calibrate(trainer, dataset, cfg.gradient_ratio, cfg.calibration_batches)
                cfg.objective.tying.weight = calibrated["weight"]
                if trainer.is_world_process_zero():
                    write_json(workspace / "metrics/calibration.json", calibrated)
        compatibility = digest(
            encoded(
                {
                    **({"instance_type": execution["ec2"]["instance_type"],
                        "runtime": execution["image_release"], "noise_key_version": 2}
                       if execution else {}),
                    **({"length_bucket_updates": cfg.length_bucket_updates} if cfg.length_bucket_updates else {}),
                    "data": ref.digest,
                    "objective": asdict(cfg.objective),
                    "world": trainer.accelerator.num_processes,
                    "arguments": cfg.sft_config,
                    "head_chunk_rows": cfg.head_chunk_rows,
                    "attention_backend": cfg.attention_backend,
                }
            )
        )
        if native_resume:
            native = json.loads((location / "meftune/checkpoint.json").read_bytes())
            if native["compatibility_digest"] != compatibility:
                raise ValueError("Checkpoint does not match this training configuration")
        owner = {
            "stage_kind": "sft",
            "run_id": context.run_id,
            "stage_id": context.stage_id,
            "compatibility_digest": compatibility,
        }
        queue = None
        queue_base = workspace / "checkpoint_jobs"
        sealed_base = (scratch / "sealed") if scratch else queue_base
        def already_saved(step):
            name = f"{step:012d}/job.json"
            return (sealed_base / name).is_file() or (queue_base / name).is_file()

        if trainer.is_world_process_zero() and not evaluation_only:
            store_root = getattr(context, "store_root", None) or str(workspace.parents[3])
            queue = CheckpointQueue(
                queue_base,
                store_root,
                f"{context.run_id}/{context.stage_id}/checkpoints/{context.attempt_id}",
                owner,
                cfg.checkpoints,
                trainer.accelerator.num_processes,
                controller_owned=bool(getattr(context, "allocation_attempt", None)),
                scratch=sealed_base,
            )

        def handoff(step):
            folder = Path(trainer.args.output_dir) / f"checkpoint-{step}"
            if already_saved(step):
                return
            tokenizer.save_pretrained(folder)
            for file in location.glob("*processor_config.json"):
                shutil.copyfile(file, folder / file.name)
            write_json(folder / "meftune/stage_config.json", asdict(cfg))
            attempt = Path(getattr(context, "allocation_attempt", None) or workspace)
            resolved = attempt.parents[2] / "config/resolved.yaml"
            if resolved.is_file():
                shutil.copyfile(resolved, folder / "meftune/resolved.yaml")
            staged = queue.enqueue(
                folder,
                step,
                trainer.state.save_steps if trainer.args.save_strategy == "steps" else 0,
                step == trainer.state.max_steps,
            )

            if (workspace / "spot.json").is_file():
                if staged is not None:
                    staged.result()
                write_json(workspace / "safe.json", {"step": step})

        if execution:
            from transformers import TrainerCallback

            class RecordEngine(TrainerCallback):
                def on_train_begin(self, args, state, control, **kwargs):
                    observed = distributed_receipt(trainer, execution, cfg)
                    if trainer.is_world_process_zero():
                        write_json(workspace / "metrics/distributed.json", observed)

            trainer.add_callback(RecordEngine())
        if getattr(context, "spot_warnings", False) and not evaluation_only:
            from transformers import TrainerCallback

            class WarningSave(TrainerCallback):
                def on_step_end(self, args, state, control, **kwargs):
                    # Broadcast the CPU controller's request so every data rank enters the same save.
                    requested = (
                        trainer.is_world_process_zero()
                        and (workspace / "spot.json").exists()
                        and not (workspace / "safe.json").exists()
                    )
                    signal = torch.tensor(int(requested), device=args.device)
                    if torch.distributed.is_initialized():
                        torch.distributed.broadcast(signal, src=0)
                    if signal.item():
                        control.should_save = True
                    return control

            trainer.add_callback(WarningSave())
        trainer.checkpoint_handoff = None if evaluation_only else handoff
        entries = []
        try:
            recovered = getattr(context, "recovery", None)
            if recovered and recovered["final"]:
                from types import SimpleNamespace

                from transformers.trainer_callback import TrainerState

                trainer.state = TrainerState.load_from_json(str(location / "trainer_state.json"))
                result = SimpleNamespace(metrics={"recovered_final": True})
            else:
                result = trainer.train(resume_from_checkpoint=str(location) if native_resume else None)
            step = trainer.state.global_step
            if evaluation_only:
                from meftune.artifacts.tuning_weights import export_for_evaluation

                entry = export_for_evaluation(trainer, tokenizer, location, workspace, context, owner, step)
                if entry is not None:
                    entries.append(entry)
            elif (
                not (recovered and recovered["final"])
                and not already_saved(step)
            ):
                trainer._save_checkpoint(trainer.model, trial=None)
            trainer.stage_metrics.emit(step)
        finally:
            if queue:
                entries = queue.finish()
                if scratch:
                    shutil.rmtree(scratch)
            if trainer.stage_metrics.wandb:
                trainer.stage_metrics.wandb.finish()
        nll = validation_nll(trainer, dev) if dev is not None else None
        convergence = {}
        if cfg.convergence_every_steps and trainer.is_world_process_zero():
            journal = Path(getattr(context, "allocation_attempt", None) or workspace) / "convergence.json"
            trace = json.loads(journal.read_bytes())
            write_json(workspace / "metrics/convergence.json", trace)
            convergence["convergence"] = {k: trace.get(k) for k in (
                "panel_sha256", "training_overlap", "tolerance_nats_per_token",
                "complete", "earliest_sustained", "best", "last")}

        hours = (
            (monotonic() - started) * trainer.accelerator.num_processes / 3600
            if trainer.args.device.type == "cuda"
            else 0.0
        )
        final = None
        if trainer.is_world_process_zero():
            if getattr(context, "allocation_attempt", None):
                prior = {}
                for epoch in range(int(workspace.name)):
                    queue_dir = (
                        Path(context.allocation_attempt) / "allocations" / str(epoch) / "checkpoint_jobs"
                    )
                    for job in sorted(queue_dir.glob("*/job.json")):
                        entry = await_publication(job.parent)
                        prior[entry["step"]] = entry
                prior.update({e["step"]: e for e in entries})
                entries = [prior[k] for k in sorted(prior)]
            final = ArtifactRef(**entries[-1]["model"])
            write_json(
                workspace / "metrics/metrics.json",
                {
                    **result.metrics,
                    **convergence,
                    "step": step,
                    "examples_per_epoch": len(dataset),
                    "parent": parent,
                    "validation_nll": nll,
                    "gpu_hours": hours,
                    "tie_weight": cfg.objective.tying.weight,
                },
            )
            write_json(workspace / "checkpoint_index/index.json", {"checkpoints": entries})
        return StageResult(
            {
                "final_model": final,
                "metrics": "metrics",
                "checkpoint_index": "checkpoint_index",
            },
            {"step": step},
        )
