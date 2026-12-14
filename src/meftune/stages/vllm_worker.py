"""Offline generation worker. Executed by the inference interpreter, independently of TRL."""

import json
import os
import sys

VLLM_VERSION = "0.35.0"


def generate_batch(llm, requests, sampling_params):
    prompts = [{"prompt_token_ids": request["ids"]} for request in requests]
    params = [sampling_params(**request["sampling"]) for request in requests]
    for prompt, sampling in zip(prompts, params, strict=True):
        if (
            len(prompt["prompt_token_ids"]) + sampling.max_tokens
            > llm.model_config.max_model_len
        ):
            raise ValueError(
                "Evaluation prompt plus requested output exceeds the engine context"
            )
    results = llm.generate(prompts, params, use_tqdm=False)
    rows = []
    for prompt, result in zip(prompts, results, strict=True):
        if result.prompt_token_ids != prompt["prompt_token_ids"]:
            raise ValueError(
                "Engine returned a different or reordered evaluation prompt"
            )
        (answer,) = result.outputs
        if not result.finished or answer.finish_reason not in {"length", "stop"}:
            raise RuntimeError(f"Unfinished evaluation request: {answer.finish_reason}")
        rows.append(
            {
                "completion": answer.text,
                "input_tokens": len(result.prompt_token_ids),
                "output_tokens": len(answer.token_ids),
                "finish_reason": answer.finish_reason,
            }
        )
    return rows


def main():
    # vLLM and its native libraries may log on stdout. Keep the response pipe private.
    with os.fdopen(os.dup(1), "w", buffering=1) as responses:
        os.dup2(2, 1)
        try:
            from vllm import LLM, SamplingParams, __version__

            if __version__ != VLLM_VERSION:
                raise RuntimeError(f"Expected vLLM {VLLM_VERSION}, found {__version__}")
            llm = LLM(**json.loads(sys.stdin.readline()))
            print(json.dumps({"ready": __version__}), file=responses)
            for line in sys.stdin:
                rows = generate_batch(llm, json.loads(line), SamplingParams)
                print(json.dumps({"rows": rows}), file=responses)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=responses)
            raise


if __name__ == "__main__":
    main()
