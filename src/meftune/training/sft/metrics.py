"""Reduce additive statistics across data replicas before one writer emits each interval."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

FIELDS = (
    "ce_sum",
    "tie_sum",
    "correct",
    "entropy_sum",
    "ce_tokens",
    "tie_tokens",
    "noise_tokens",
    "input_tokens",
    "physical_tokens",
    "padded_tokens",
    "noise_squared_norm",
    "noised_coordinates",
)


def interval(values, elapsed):
    s = dict(zip(FIELDS, values, strict=True))

    def ratio(n, d):
        return s[n] / s[d] if s[d] else None

    return {
        **s,
        "ce": ratio("ce_sum", "ce_tokens"),
        "tie": ratio("tie_sum", "tie_tokens"),
        "token_accuracy": ratio("correct", "ce_tokens"),
        "entropy_nats": ratio("entropy_sum", "ce_tokens"),
        "embedding_noise_rms": (s["noise_squared_norm"] / s["noised_coordinates"])
        ** 0.5
        if s["noised_coordinates"]
        else 0.0,
        "repeated_view_tokens": s["physical_tokens"] - s["input_tokens"],
        "wall_seconds": elapsed,
        "useful_tokens_per_second": s["input_tokens"] / elapsed if elapsed else None,
        "view_tokens_per_second": s["physical_tokens"] / elapsed if elapsed else None,
    }


class Metrics:
    def __init__(self, trainer, context, project, enabled, *, model_source=""):
        self.trainer = trainer
        self.main = trainer.is_world_process_zero()
        self.root = Path(context.workspace) / "metrics"
        self.pending = None
        self.device_events = []
        self.clock = monotonic()
        self.started = self.clock
        self.seconds = {"data_wait": 0.0, "forward_backward": 0.0, "checkpoint": 0.0}
        self.wandb = None
        if self.main:
            self.root.mkdir(exist_ok=True)
            if enabled and os.environ.get("WANDB_MODE") != "disabled":
                from meftune.orchestration.tracking import open_run
                from meftune.orchestration.run_labels import experiment_labels

                stage = getattr(context, "stage", None)
                settings = {"objective": asdict(stage.objective), "gradient_ratio": stage.gradient_ratio} if stage else {}
                labels = experiment_labels(
                    getattr(context, "tracking_labels", None) or {}, "sft",
                    [{"kind": "sft", "settings": settings}], stage_id=context.stage_id,
                    model=model_source, deployment=getattr(context, "execution_profile", None),
                    attempt=context.attempt_id,
                )
                self.wandb = open_run(
                    Path(context.workspace) / "tracking", project=project, group=context.run_id, job_type="sft",
                    id=f"{context.run_id}-{context.stage_id}-{context.attempt_id}",
                    **labels,
                )
                from meftune.artifacts.store import write_json

                if isinstance(self.wandb.entity, str) and self.wandb.entity:
                    write_json(Path(context.workspace) / "tracking/identity.json", {
                        "entity": self.wandb.entity, "project": self.wandb.project,
                        "id": self.wandb.id, "group": context.run_id,
                    })

    def add(self, stats, inputs, views):
        if not self.trainer.model.training:
            return
        mask = inputs["attention_mask"]
        real = mask.sum()
        values = torch.stack(
            [
                *stats[:4].detach(),
                (inputs["targets"] != -100).sum(),
                inputs["tie_mask"].sum(),
                inputs["noise_mask"].sum(),
                real,
                real * views,
                (mask.numel() - real) * views,
                *stats[4:].detach(),
            ]
        ).double()
        self.pending = values if self.pending is None else self.pending + values

    def emit(self, step):
        if self.pending is None:
            return
        if self.device_events:
            self.device_events[-1][1].synchronize()
            self.seconds["device_forward_backward"] = (
                sum(start.elapsed_time(end) for start, end in self.device_events) / 1000
            )
            self.device_events.clear()
        now = monotonic()
        all_values = self.trainer.accelerator.reduce(self.pending, reduction="sum")
        # Report critical-path time from the slowest rank in each category.
        seconds = torch.tensor(
            [now - self.clock, *self.seconds.values()],
            device=all_values.device,
            dtype=torch.float64,
        )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(seconds, op=torch.distributed.ReduceOp.MAX)
        elapsed, *phases = seconds.tolist()
        if self.main:
            row = {
                **interval(all_values.tolist(), elapsed),
                "step": step,
                "elapsed_wall_seconds": now - self.started,
                **{
                    k + "_seconds": v for k, v in zip(self.seconds, phases, strict=True)
                },
            }
            with (self.root / "training.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.track(row, step)
        self.clock = now
        self.pending = None
        self.seconds = dict.fromkeys(self.seconds, 0.0)

    def track(self, row, step, *, commit=None):
        if self.wandb:
            try:
                self.wandb.log(row, step=step, commit=commit)
            except Exception as exc:  # noqa: BLE001 - the local journal remains authoritative.
                (self.root / "tracking_status.txt").write_text(
                    f"Local journal active: {type(exc).__name__}\n"
                )
