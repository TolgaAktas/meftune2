"""Calibrate one fixed tie coefficient on common ordered training minibatches."""

import math
from statistics import median

import torch

from meftune.objectives.noise import Document


def calibrate(trainer, data, ratio, batches):
    if not math.isfinite(ratio) or ratio <= 0 or batches < 1:
        raise ValueError(
            "Expected a positive gradient ratio and calibration batch count"
        )
    size = trainer.args.per_device_train_batch_size
    if len(data) < size * batches:
        raise ValueError("Insufficient distinct examples for calibration")
    scores = []
    weight = trainer.model.get_output_embeddings().weight
    if hasattr(weight, "ds_id") and weight.numel() != weight.ds_numel:
        raise ValueError(
            "Calibration requires the unpartitioned LM head or a ZeRO-2 release"
        )
    # ZeRO-2 defers placement until train(), but this pre-fit forward consumes rank-local CUDA inputs.
    if getattr(trainer, "is_deepspeed_enabled", False) and weight.device != trainer.args.device:
        trainer.model.to(trainer.args.device)
        weight = trainer.model.get_output_embeddings().weight
    mode = trainer.model.training
    trainer.model.eval()
    try:
        for i in range(batches):
            rows = [data[j] for j in range(i * size, (i + 1) * size)]
            batch = trainer._prepare_inputs(trainer.data_collator(rows))
            docs = [
                Document(j, 0, length, sample, ("calibration", i))
                for j, (sample, length) in enumerate(
                    zip(batch["sample_ids"], batch["lengths"], strict=True)
                )
            ]
            values = trainer.model(meftune_batch={**batch, "documents": docs})
            ce_n = (batch["targets"] != -100).sum().item()
            tie_n = batch["tie_mask"].sum().item()
            if not ce_n or not tie_n:
                raise ValueError("Empty calibration support")
            g = (
                torch.autograd.grad(values[0] / ce_n, weight, retain_graph=True)[0]
                .detach()
                .float()
                .norm()
                .item()
            )
            t = (
                torch.autograd.grad(values[1] / tie_n, weight)[0]
                .detach()
                .float()
                .norm()
                .item()
            )
            if not math.isfinite(g + t) or min(g, t) <= 0:
                raise ValueError("Uncalibratable gradient at LM head")
            scores.append(
                {
                    "ce_norm": g,
                    "tie_norm": t,
                    "sample_ids": batch["sample_ids"],
                    "lambda": ratio * g / t,
                }
            )
    finally:
        trainer.model.train(mode)
    coefficient = median(v["lambda"] for v in scores)
    for record in scores:
        record["achieved_ratio"] = coefficient * record["tie_norm"] / record["ce_norm"]
    return {"weight": coefficient, "target_ratio": ratio, "batches": scores}


@torch.no_grad()
def validation_nll(trainer, data):
    from types import SimpleNamespace

    from meftune.objectives.objective import head_terms

    backbone = getattr(
        trainer.model.base_model, "language_model", trainer.model.base_model
    )
    head = trainer.model.get_output_embeddings()
    trainer.model.eval()
    terms = torch.zeros(2, device=trainer.args.device, dtype=torch.float64)
    clean = SimpleNamespace(num_views=1, tying=SimpleNamespace(weight=0))
    for i in range(
        trainer.accelerator.process_index, len(data), trainer.accelerator.num_processes
    ):
        batch = trainer._prepare_inputs(trainer.data_collator([data[i]]))
        h = backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        terms[0] += head_terms(
            head,
            [h],
            batch["targets"],
            batch["tie_mask"],
            clean,
            trainer.head_chunk_rows,
        )[0]
        terms[1] += (batch["targets"] != -100).sum()
    total, n = trainer.accelerator.reduce(terms, reduction="sum").tolist()
    if n == 0:
        raise ValueError("No held-out CE targets")
    return total / n
