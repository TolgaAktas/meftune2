"""Trace clean teacher-forced loss on a fixed panel during a sequential, one-pass SFT job."""

import json
import math
from itertools import accumulate
from pathlib import Path

from transformers import TrainerCallback

from meftune.artifacts.store import digest, encoded, write_json
from meftune.training.sft.calibration import validation_nll


def summarize(points, tolerance):
    if not points:
        return {}
    best = min(points, key=lambda p: p["panel_nll"])
    # Only call an early plateau when at least two later measurements confirm it.
    first = None
    for i, point in enumerate(points[:-2]):
        if all(p["panel_nll"] <= best["panel_nll"] + tolerance for p in points[i:]):
            first = point
            break
    return {"best": best, "earliest_sustained": first, "last": points[-1]}


class Convergence(TrainerCallback):
    def __init__(self, trainer, train, dev, context):
        self.trainer = trainer
        cfg = context.stage
        self.every = cfg.convergence_every_steps
        self.tolerance = cfg.convergence_tolerance_nats
        if (
            self.every < 1
            or cfg.convergence_panel_size < 1
            or not 0 <= self.tolerance < math.inf
        ):
            raise ValueError("Invalid SFT convergence measurement settings")
        args = trainer.args
        if (
            args.train_sampling_strategy != "sequential"
            or args.num_train_epochs != 1
            or args.dataloader_drop_last
            or args.max_steps > 0
        ):
            raise ValueError(
                "The sample-budget trace requires one sequential pass over all examples"
            )
        self.batch = (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * trainer.accelerator.num_processes
        )
        self.tokens = list(accumulate(train["length"], initial=0))
        ids = list(dev["sample_id"])
        indices = sorted(
            range(len(ids)), key=lambda i: digest(encoded([args.seed, ids[i]]))
        )[: cfg.convergence_panel_size]
        if not indices:
            raise ValueError("Convergence measurement requires a nonempty panel")
        self.panel = dev.select(indices)
        selected = [ids[i] for i in indices]
        self.info = {
            "panel_examples": len(selected),
            "panel_sha256": digest(encoded(selected)),
            "panel_ids": selected,
            "training_overlap": len(set(train["sample_id"]).intersection(selected)),
            "tolerance_nats_per_token": self.tolerance,
            "every_steps": self.every,
            "examples_per_complete_step": self.batch,
        }
        self.output = Path(context.workspace) / "metrics/convergence.json"
        self.journal = (
            Path(getattr(context, "allocation_attempt", None) or context.workspace)
            / "convergence.json"
        )
        self.points = []

    def on_train_begin(self, args, state, control, **kwargs):
        if self.trainer.is_world_process_zero() and self.journal.exists():
            saved = json.loads(self.journal.read_bytes())
            if saved["panel_sha256"] != self.info["panel_sha256"]:
                raise ValueError("Resume would change the SFT convergence panel")
            self.points = [p for p in saved["points"] if p["step"] < state.global_step]
        self.measure(state)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            self.measure(state)

    def measure(self, state):
        was_training = self.trainer.model.training
        try:
            value = validation_nll(self.trainer, self.panel)
        finally:
            self.trainer.model.train(was_training)
        if not math.isfinite(value):
            raise ValueError("Nonfinite clean validation NLL in convergence probe")
        if not self.trainer.is_world_process_zero():
            return
        count = min(len(self.tokens) - 1, state.global_step * self.batch)
        point = {
            "step": state.global_step,
            "examples": count,
            "input_tokens": self.tokens[count],
            "panel_nll": value,
        }
        self.points.append(point)
        complete = state.global_step == state.max_steps
        report = {
            **self.info,
            "complete": complete,
            "points": self.points,
            **(summarize(self.points, self.tolerance) if complete else {}),
        }
        write_json(self.journal, report)
        write_json(self.output, report)
        self.trainer.stage_metrics.track(
            {f"convergence/{k}": v for k, v in point.items()}, state.global_step, commit=False
        )
