"""Small vLLM API double for the offline pipeline test. Greedily decode real fixture weights."""

import os
import runpy
import sys
from types import SimpleNamespace

__version__ = "0.35.0"
SamplingParams = SimpleNamespace


class LLM:
    def __init__(self, model, tokenizer, **kwargs):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.net = AutoModelForCausalLM.from_pretrained(
            model, local_files_only=True
        ).eval()
        self.tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
        self.model_config = SimpleNamespace(
            max_model_len=self.net.config.max_position_embeddings
        )

    def generate(self, prompts, params, *, use_tqdm):
        import torch

        responses = []
        for prompt, sampling in zip(prompts, params, strict=True):
            assert sampling.temperature == 0
            ids = prompt["prompt_token_ids"]
            generated = []
            reason = "length"
            with torch.inference_mode():
                for _ in range(sampling.max_tokens):
                    scores = self.net(torch.tensor([ids + generated])).logits[0, -1]
                    generated.append(scores.argmax().item())
                    if generated[-1] in sampling.stop_token_ids:
                        reason = "stop"
                        break
            answer = SimpleNamespace(
                text=self.tok.decode(generated, skip_special_tokens=True),
                token_ids=generated,
                finish_reason=reason,
            )
            responses.append(
                SimpleNamespace(prompt_token_ids=ids, outputs=[answer], finished=True)
            )
        return responses


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    sys.modules["vllm"] = sys.modules[__name__]
    runpy.run_path(sys.argv[1], run_name="__main__")
