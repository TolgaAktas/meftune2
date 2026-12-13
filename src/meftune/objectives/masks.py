"""Independent selectors for input perturbations, output disagreement and shifted CE."""

from dataclasses import dataclass

import torch


@dataclass
class Masks:
    targets: torch.Tensor  # target token ID at the predictor row, or -100
    noise: torch.Tensor
    tie: torch.Tensor


def selectors(ids, labels, documents, assistant, controls, objective, excluded_ids):
    real = documents >= 0

    def region(name):
        if name == "all":
            return real
        if name == "assistant":
            return assistant & real
        if name == "prompt":
            return real & ~assistant
        raise ValueError(f"Unknown token selector {name!r}")

    targets = torch.full_like(labels, -100)
    same = real[:, :-1] & (documents[:, :-1] == documents[:, 1:])
    active = same & region(objective.supervision.tokens)[:, 1:]
    targets[:, :-1] = torch.where(active, labels[:, 1:], -100)
    noise = region(objective.noise.tokens)
    for token in excluded_ids:
        noise = noise & (ids != token)
    if objective.noise.exclude_template_controls:
        noise = noise & ~controls
    tie = (
        targets != -100
        if objective.tying.tokens == "supervised_predictions"
        else region(objective.tying.tokens)
    )
    return Masks(targets, noise, tie)


def special_ids(tokenizer, names, *, eos_ids=()):
    result = set()
    for name in names:
        if name not in ("bos", "eos", "pad"):
            raise ValueError(f"Unknown special token {name!r}")
        value = getattr(tokenizer, name + "_token_id", None)
        if value is not None:
            result.add(value)
        if name == "eos":
            result.update(eos_ids)
    return sorted(result)
