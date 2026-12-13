"""Rowwise output ties. Optional process group partitions the true vocabulary unequally."""

import math

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_reduce


def tie_rows(left, right, kind, *, group=None, norm_floor=1e-6):
    if left.shape != right.shape or left.ndim != 2 or left.shape[-1] < 1:
        raise ValueError("Expected corresponding row-by-vocabulary logits")
    if left.dtype != torch.float64:
        left, right = left.float(), right.float()
    if group is not None:
        width = torch.tensor(left.size(-1), device=left.device)
        dist.all_reduce(width, group=group)
    else:
        width = left.size(-1)

    def total(value):
        # Intermediate sums receive distinct adjoints from all vocabulary shards.
        return all_reduce(value, group=group) if group is not None else value

    def row_sum(x):
        return total(x.sum(-1, keepdim=True))

    if kind in ("centered_logit_l2", "centered_cosine"):
        left = left - row_sum(left) / width
        right = right - row_sum(right) / width
    if kind in ("raw_logit_l2", "centered_logit_l2"):
        cost = (left - right).square().sum(-1) / width
    elif kind == "centered_cosine":
        if norm_floor <= 0:
            raise ValueError("Cosine norm floor must be positive")

        def unit(x):
            return x / row_sum(x.square()).clamp_min(norm_floor**2).sqrt()

        cost = 0.5 * (unit(left) - unit(right)).square().sum(-1)
    elif kind == "jsd":

        def log_prob(x):
            shift = x.detach().amax(-1, keepdim=True)
            if group is not None:
                dist.all_reduce(shift, op=dist.ReduceOp.MAX, group=group)
            centered = x - shift
            return centered - row_sum(centered.exp()).log()

        a, b = log_prob(left), log_prob(right)
        mix = torch.logaddexp(a, b) - math.log(2)
        cost = 0.5 * (a.exp() * (a - mix) + b.exp() * (b - mix)).sum(-1)
    else:
        raise ValueError(f"Unknown tie {kind!r}")
    if group is None:
        return cost
    # The replicated final scalar has one logical adjoint, not one per vocabulary shard.
    value = cost.detach().clone()
    dist.all_reduce(value, group=group)
    return value + (cost - cost.detach())


def global_mean(local_sum, global_count, *, data_parallel_size=1):
    """Normalize local gradient contributions before DDP's mean across replicas."""
    return local_sum * data_parallel_size / max(1, global_count)
