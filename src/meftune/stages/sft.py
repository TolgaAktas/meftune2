"""SFT stage entry point. The launcher supplies rank information through torchrun."""

import shutil
from pathlib import Path

from meftune.artifacts.store import write_json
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
        import torch
        from datasets import Dataset
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )
        from trl import SFTConfig

        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        cfg = context.stage
        workspace = Path(context.workspace)
        location, parent, capability = model_location(context, inputs)
        if capability.endswith("_resume"):
            raise ValueError("A native resume requires the checkpoint restore handler")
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
        try:
            result = trainer.train()
            trainer.stage_metrics.emit(trainer.state.global_step)
        finally:
            if trainer.stage_metrics.wandb:
                trainer.stage_metrics.wandb.finish()

        final = workspace / "final_model"
        trainer.save_model(str(final))
        trainer.accelerator.wait_for_everyone()
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(final)
            for file in location.glob("*processor_config.json"):
                shutil.copyfile(file, final / file.name)
            write_json(
                workspace / "metrics/metrics.json",
                {**result.metrics, "step": trainer.state.global_step, "parent": parent},
            )
            write_json(
                workspace / "checkpoint_index/index.json",
                {
                    "checkpoints": [
                        {
                            "step": trainer.state.global_step,
                            "stage_output": "final_model",
                        }
                    ]
                },
            )
        return StageResult(
            {
                "final_model": "final_model",
                "metrics": "metrics",
                "checkpoint_index": "checkpoint_index",
            },
            {"step": trainer.state.global_step},
        )
