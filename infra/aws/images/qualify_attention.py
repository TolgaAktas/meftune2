"""Exercise Qwen3.5-4B's BF16 causal GQA shape in the installed Transformers backend."""

import argparse
import json
import statistics

import torch
from torch.nn.functional import scaled_dot_product_attention


def sdpa(q, k, v):
    return scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
    ).transpose(1, 2)


def attention(backend):
    if backend == "sdpa":
        return sdpa, torch.__version__
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

    from meftune.infrastructure.ec2_single import local_flash_version

    kernel_version = local_flash_version(backend)

    def forward(q, k, v):
        return _flash_attention_forward(
            q, k, v, None, q.shape[1], True, attn_implementation=backend
        )

    return forward, kernel_version


def inputs(length):
    return [
        torch.randn(
            1,
            length,
            heads,
            256,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for heads in (16, 4, 4)
    ]


def check_reference(forward):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    tensors = inputs(129)
    result = forward(*tensors)
    upstream = torch.randn_like(result)
    grads = torch.autograd.grad(result, tensors, upstream)
    fp32 = [x.detach().float().requires_grad_() for x in tensors]
    with sdpa_kernel(SDPBackend.MATH):
        reference = sdpa(*fp32)
        expected_grads = torch.autograd.grad(reference, fp32, upstream.float())
    errors = {}
    for key, actual, expected in zip(
        ("output", "dq", "dk", "dv"),
        (result, *grads),
        (reference, *expected_grads),
        strict=True,
    ):
        error = (
            (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)
        ).item()
        if not error < 0.025:
            raise ValueError(
                f"{key} relative L2 error {error} exceeds the BF16 smoke tolerance"
            )
        errors[key] = error
    return errors


def run(backend, length, repeats):
    torch.manual_seed(17)
    toolchain = {}
    if torch.cuda.get_device_capability() == (10, 3):
        from qualify_triton import check_native_kernel

        toolchain["native_toolchain"] = check_native_kernel(length)
    forward, kernel_version = attention(backend)
    errors = check_reference(forward)
    tensors = inputs(length)
    upstream = torch.randn_like(tensors[0])
    milliseconds = []
    for step in range(repeats + 1):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = forward(*tensors)
        grads = torch.autograd.grad(result, tensors, upstream)
        end.record()
        end.synchronize()
        if step == 0:
            if not all(t.isfinite().all().item() for t in (result, *grads)):
                raise ValueError(
                    "Nonfinite attention output or gradients at requested length"
                )
        else:
            milliseconds.append(start.elapsed_time(end))
        del result, grads
    return {
        **toolchain,
        "backend": backend,
        "version": kernel_version,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "length": length,
        "relative_l2_against_fp32": errors,
        "median_forward_backward_ms": statistics.median(milliseconds),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", choices=["flash_attention_4", "flash_attention_3", "sdpa"]
    )
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.length, args.repeats) < 1:
        parser.error("length and repeats must be positive")
    print(json.dumps(run(args.backend, args.length, args.repeats), indent=2))
