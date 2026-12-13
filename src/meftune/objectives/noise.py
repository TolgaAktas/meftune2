"""Stateless per-document RNG streams so checkpoint recomputation replays each noisy view."""

import math
from dataclasses import dataclass

import torch

from meftune.artifacts.store import digest, encoded


@dataclass(frozen=True)
class Document:
    batch: int
    start: int
    length: int
    sample_id: str
    occurrence: int | tuple[int, ...]


def perturb(embeddings, mask, documents, settings, *, seed, view):
    if settings.scheme == "none" or settings.alpha == 0:
        return embeddings
    if settings.scheme not in ("neftune", "fixed_reference"):
        raise ValueError(f"Unknown noise scheme {settings.scheme}")
    perturbation = torch.zeros_like(embeddings)
    for doc in documents:
        denominator = (
            doc.length if settings.scheme == "neftune" else settings.reference_length
        )
        if not denominator or denominator <= 0:
            raise ValueError("Noise reference length must be positive")
        g = torch.Generator(device=embeddings.device)
        key = encoded([seed, doc.sample_id, doc.occurrence, view])
        g.manual_seed(int(digest(key)[:16], 16))
        segment = slice(doc.start, doc.start + doc.length)
        shape = (doc.length, embeddings.size(-1))
        dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
        delta = torch.empty(shape, device=embeddings.device, dtype=dtype).uniform_(
            -1, 1, generator=g
        )
        delta.mul_(settings.alpha / math.sqrt(denominator * shape[1]))
        perturbation[doc.batch, segment] = delta * mask[doc.batch, segment, None]
    return embeddings + perturbation
