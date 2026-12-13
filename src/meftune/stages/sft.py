"""SFT stage entry point. The launcher supplies rank information through torchrun."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.checkpoints import CheckpointQueue
from meftune.artifacts.manifest import ArtifactRef
from meftune.artifacts.store import digest, encoded, write_json
from meftune.orchestration.contracts import StageResult


def model_location(context, inputs):
    from hydra.utils import get_class

    from meftune.configuration.compose import adapter
    from meftune.configuration.schema import ModelConfig

    if inputs.bindings.get("model"):
        cfg = adapter(inputs.bindings["model"][0]["settings"], ModelConfig, "model")
        model = get_class(cfg._target_)(cfg, context)
        snapshot = model.resolve(Path(context.workspace).parents[3] / ".cache/models")
        return snapshot.path, snapshot.digest, snapshot.capability
    (ref,) = inputs.artifacts["model"]
    return Path(ref.local_path), ref.digest, "portable"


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
        options = {**cfg.sft_config, "output_dir": str(workspace / "training")}
        args = SFTConfig(**options)
        if args.max_length and max(dataset["length"]) > args.max_length:
            raise ValueError(
                "Prepared dataset contains a document exceeding the fit-stage length"
            )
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
        from meftune.training.sft.metrics import Metrics

        trainer.stage_metrics = Metrics(
            trainer, context, cfg.tracking_project, cfg.wandb_enabled
        )
        if cfg.gradient_ratio is not None:
            if native_resume:
                saved = json.loads(
                    (location / "meftune/stage_config.json").read_bytes()
                )
                cfg.objective.tying.weight = saved["objective"]["tying"]["weight"]
            else:
                calibrated = calibrate(
                    trainer, dataset, cfg.gradient_ratio, cfg.calibration_batches
                )
                cfg.objective.tying.weight = calibrated["weight"]
                if trainer.is_world_process_zero():
                    write_json(workspace / "metrics/calibration.json", calibrated)
        compatibility = digest(
            encoded(
                {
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
                raise ValueError(
                    "Checkpoint does not match this training configuration"
                )
        owner = {
            "stage_kind": "sft",
            "run_id": context.run_id,
            "stage_id": context.stage_id,
            "compatibility_digest": compatibility,
        }
        queue = None
        queue_base = workspace / "checkpoint_jobs"
        if trainer.is_world_process_zero():
            store_root = getattr(context, "store_root", None) or str(
                workspace.parents[3]
            )
            queue = CheckpointQueue(
                queue_base,
                store_root,
                f"{context.run_id}/{context.stage_id}/checkpoints/{context.attempt_id}",
                owner,
                cfg.checkpoints,
                trainer.accelerator.num_processes,
            )

        def handoff(step):
            folder = Path(trainer.args.output_dir) / f"checkpoint-{step}"
            if (queue_base / f"{step:012d}" / "job.json").is_file():
                return
            tokenizer.save_pretrained(folder)
            for file in location.glob("*processor_config.json"):
                shutil.copyfile(file, folder / file.name)
            write_json(folder / "meftune/stage_config.json", asdict(cfg))
            resolved = workspace.parents[2] / "config/resolved.yaml"
            if resolved.is_file():
                shutil.copyfile(resolved, folder / "meftune/resolved.yaml")
            queue.enqueue(
                folder,
                step,
                trainer.state.save_steps
                if trainer.args.save_strategy == "steps"
                else 0,
                step == trainer.state.max_steps,
            )

        trainer.checkpoint_handoff = handoff
        entries = []
        try:
            result = trainer.train(
                resume_from_checkpoint=str(location) if native_resume else None
            )
            step = trainer.state.global_step
            if not (queue_base / f"{step:012d}" / "job.json").exists():
                trainer._save_checkpoint(trainer.model, trial=None)
            trainer.stage_metrics.emit(step)
        finally:
            if queue:
                entries = queue.finish()
            if trainer.stage_metrics.wandb:
                trainer.stage_metrics.wandb.finish()
        nll = None
        if validation := inputs.artifacts.get("validation"):
            (val,) = validation
            dev = Dataset.from_parquet(str(Path(val.local_path) / "documents.parquet"))
            nll = validation_nll(trainer, dev)
        hours = (
            (monotonic() - started) * trainer.accelerator.num_processes / 3600
            if trainer.args.device.type == "cuda"
            else 0.0
        )
        final = None
        if trainer.is_world_process_zero():
            final = ArtifactRef(**entries[-1]["model"])
            write_json(
                workspace / "metrics/metrics.json",
                {
                    **result.metrics,
                    "step": step,
                    "parent": parent,
                    "validation_nll": nll,
                    "gpu_hours": hours,
                    "tie_weight": cfg.objective.tying.weight,
                },
            )
            write_json(
                workspace / "checkpoint_index/index.json", {"checkpoints": entries}
            )
        return StageResult(
            {
                "final_model": final,
                "metrics": "metrics",
                "checkpoint_index": "checkpoint_index",
            },
            {"step": step},
        )
