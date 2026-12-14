"""Check Qwen3.5-4B's gated linear attention through Triton on B300."""
import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from triton import __version__ as triton_version, knobs


def gated_delta_step(length, *, reference):
    # Transformers repeats Qwen's 16 query/key heads to the 32 value heads before this call.
    shape = (1, length, 32, 128)
    q, k, v = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for _ in range(3)
    ]
    g = (-torch.rand(shape[:-1], device="cuda")).requires_grad_()
    beta = torch.rand(shape[:-1], device="cuda", dtype=torch.bfloat16).requires_grad_()
    inputs = (q, k, v, g, beta)
    upstream = torch.randn_like(v)
    out, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    grads = torch.autograd.grad(out, inputs, upstream)
    if not all(x.isfinite().all().item() for x in (out, *grads)):
        raise ValueError(f"Nonfinite Gated DeltaNet output or derivative at length {length}")
    if not reference:
        return
    fp32 = [x.detach().float().requires_grad_() for x in inputs]
    rq, rk, rv, rg, rb = fp32
    gold, _ = naive_recurrent_gated_delta_rule(
        F.normalize(rq, dim=-1), F.normalize(rk, dim=-1), rv, rb, rg
    )
    expected = torch.autograd.grad(gold, fp32, upstream.float())
    errors = {}
    for key, actual, target in zip(
        ("output", "dq", "dk", "dv", "dg", "dbeta"), (out, *grads), (gold, *expected), strict=True
    ):
        error = ((actual.float() - target).norm() / target.norm().clamp_min(1e-12)).item()
        if not error < 0.035:
            raise ValueError(f"Gated DeltaNet {key} relative L2 error {error} exceeds BF16 tolerance")
        errors[key] = error
    return errors


def check_native_kernel(length):
    errors = gated_delta_step(129, reference=True)
    gated_delta_step(length, reference=False)
    return {
        "triton": triton_version,
        "ptxas": knobs.nvidia.ptxas.version,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "gated_delta_reference_relative_l2": errors,
        "gated_delta_finite_backward_length": length,
    }
