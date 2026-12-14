"""Text-only SFT loss over independent documents and bounded LM-head row blocks."""

from functools import wraps

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from meftune.objectives.noise import perturb
from meftune.objectives.tying import tie_rows


def head_terms(head, hidden, targets, tie_mask, settings, chunk_size):
    flat = [h.reshape(-1, h.size(-1)) for h in hidden]
    targets, tie_mask = targets.flatten(), tie_mask.flatten()
    use_tie = settings.num_views == 2 and settings.tying.weight > 0
    totals = None

    def reduce_chunk(labels, selected, *states):
        logits = [head(h) for h in states]
        logits = [v if v.dtype == torch.float64 else v.float() for v in logits]
        ces = [
            F.cross_entropy(v, labels, ignore_index=-100, reduction="sum")
            for v in logits
        ]
        ce = sum(ces) / len(ces)
        tie = ce.new_zeros(())
        if use_tie:
            tie = tie_rows(logits[0], logits[1], settings.tying.loss).masked_fill(~selected, 0).sum()
        with torch.no_grad():
            correct = sum(
                ((v.argmax(-1) == labels) & (labels != -100)).sum() for v in logits
            ) / len(ces)
            entropy = ce.new_zeros(())
            for v in logits:
                log_probs = v.log_softmax(-1)
                per_token = -(log_probs.exp() * log_probs).sum(-1)
                entropy += per_token.masked_fill(labels == -100, 0).sum()
            entropy /= len(ces)
        return torch.stack((ce, tie, correct, entropy))

    for start in range(0, targets.numel(), chunk_size):
        sl = slice(start, start + chunk_size)
        args = (targets[sl], tie_mask[sl], *(h[sl] for h in flat))
        block = (
            checkpoint(reduce_chunk, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else reduce_chunk(*args)
        )
        totals = block if totals is None else totals + block
    return totals


def bind_objective(model, settings, *, chunk_size, seed):
    """Run both backbones and the head inside one outer DDP/DeepSpeed forward."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    original = model.forward
    backbone = getattr(model.base_model, "language_model", model.base_model)
    head = model.get_output_embeddings()
    if backbone is model or head is None:
        raise ValueError(
            "Text adapter requires an independent causal backbone and LM head"
        )

    @wraps(original)
    def forward(*args, meftune_batch=None, **kwargs):
        if meftune_batch is None:
            return original(*args, **kwargs)
        batch = meftune_batch
        hidden = []
        energy = torch.zeros((), device=batch["input_ids"].device)
        coordinates = torch.zeros_like(energy)
        for view in range(settings.num_views):
            features = {"input_ids": batch["input_ids"]}
            if settings.noise.scheme != "none" and settings.noise.alpha:
                emb = model.get_input_embeddings()(batch["input_ids"])
                augmented = perturb(
                    emb,
                    batch["noise_mask"],
                    batch["documents"],
                    settings.noise,
                    seed=seed,
                    view=view,
                )
                features = {"inputs_embeds": augmented}
                with torch.no_grad():
                    energy += (
                        (augmented.detach().float() - emb.detach().float())
                        .square()
                        .sum()
                    )
                    coordinates += batch["noise_mask"].sum() * emb.size(-1)
            result = backbone(
                **features,
                attention_mask=batch["attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            hidden.append(result.last_hidden_state)
        terms = head_terms(
            head, hidden, batch["targets"], batch["tie_mask"], settings, chunk_size
        )

        return torch.cat((terms, torch.stack((energy, coordinates))))

    model.forward = forward
