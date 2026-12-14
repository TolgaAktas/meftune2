import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from meftune.configuration.compose import compose_experiment
from meftune.stages.vllm_engine import open_engine, worker_environment
from meftune.stages.vllm_worker import generate_batch


class EngineTests(unittest.TestCase):
    def test_torchrun_ranks_are_independent(self):
        with patch.dict(
            os.environ,
            {
                "CUDA_VISIBLE_DEVICES": "GPU-b,GPU-a",
                "RANK": "15",
                "LOCAL_RANK": "1",
                "WORLD_SIZE": "16",
                "MASTER_PORT": "9999",
                "TORCHELASTIC_RUN_ID": "train",
                "TRITON_PTXAS_PATH": "/training/ptxas",
                "PYTHONPATH": "/training/src",
            },
            clear=True,
        ):
            env = worker_environment(1, False, "/eval/bin/python")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-a")
            self.assertTrue(env["PATH"].startswith("/eval/bin"))
            self.assertFalse(
                set(env)
                & {
                    "RANK",
                    "WORLD_SIZE",
                    "LOCAL_RANK",
                    "MASTER_PORT",
                    "TORCHELASTIC_RUN_ID",
                    "TRITON_PTXAS_PATH",
                    "PYTHONPATH",
                }
            )
            self.assertEqual(
                worker_environment(0, True, "/eval/bin/python")["CUDA_VISIBLE_DEVICES"],
                "",
            )
            with self.assertRaisesRegex(ValueError, "No visible GPU"):
                worker_environment(2, False, "/eval/bin/python")

    def test_batch_order_counts_and_context(self):
        def result(ids, reason):
            answer = SimpleNamespace(text="answer", token_ids=[2], finish_reason=reason)
            return SimpleNamespace(
                prompt_token_ids=ids, outputs=[answer], finished=True
            )

        llm = Mock()
        llm.model_config.max_model_len = 3
        first, second = result([1], "stop"), result([2, 1], "length")
        llm.generate.return_value = [first, second]
        requests = [
            {"ids": r.prompt_token_ids, "sampling": {"max_tokens": 1, "seed": i}}
            for i, r in enumerate([first, second])
        ]
        rows = generate_batch(llm, requests, SimpleNamespace)
        args, kwargs = llm.generate.call_args
        self.assertEqual([p["prompt_token_ids"] for p in args[0]], [[1], [2, 1]])
        self.assertEqual([p.seed for p in args[1]], [0, 1])
        self.assertFalse(kwargs["use_tqdm"])
        self.assertEqual([r["finish_reason"] for r in rows], ["stop", "length"])
        self.assertEqual([r["input_tokens"] for r in rows], [1, 2])
        llm.generate.return_value = [second, first]
        with self.assertRaisesRegex(ValueError, "reordered"):
            generate_batch(llm, requests, SimpleNamespace)
        llm.generate.return_value = [first]
        with self.assertRaises(ValueError):
            generate_batch(llm, requests, SimpleNamespace)
        llm.model_config.max_model_len = 2
        with self.assertRaisesRegex(ValueError, "exceeds"):
            generate_batch(llm, requests, SimpleNamespace)

    @unittest.skipUnless(
        os.environ.get("MEFTUNE_TEST_VLLM_MODEL"),
        "requires a local checkpoint and GPU vLLM runtime",
    )
    def test_native_engine_decodes_checkpoint(self):
        from transformers import AutoTokenizer

        from meftune.stages.infer import (
            chat_end_token,
            checkpoint_decoding,
            prepare_request,
        )

        location = Path(os.environ["MEFTUNE_TEST_VLLM_MODEL"]).resolve(strict=True)
        cfg = compose_experiment("evaluate_only").stages[0]
        cfg.max_model_len, cfg.max_new_tokens = 1024, 16
        if cpu := os.environ.get("MEFTUNE_TEST_CPU_VLLM_PYTHON"):
            cfg.use_cpu, cfg.engine_python = True, cpu
        tok = AutoTokenizer.from_pretrained(location, local_files_only=True)
        item = SimpleNamespace(
            prompt=[{"role": "user", "content": "What is 2+2?"}], stop=[]
        )
        eos, defaults = checkpoint_decoding(location)
        request = prepare_request(
            tok, item, 0.0, 1.0, 17, 16, eos, chat_end_token(tok), defaults
        )
        with open_engine(
            location, cfg, SimpleNamespace(local_process_index=0)
        ) as generate:
            rows = generate([request, request])
            self.assertEqual(rows[0], rows[1])
            self.assertGreater(rows[0]["output_tokens"], 0)
            self.assertLessEqual(rows[0]["output_tokens"], 16)
            turn = chat_end_token(tok)
            if turn is not None and turn not in eos:
                raw = SimpleNamespace(prompt="What is 2+2?", stop=[])
                probes = [
                    prepare_request(tok, prompt, 0.0, 1.0, 17, 3, eos, turn, defaults)
                    for prompt in [item, raw]
                ]
                for probe in probes:
                    probe["sampling"]["allowed_token_ids"] = [turn]
                chat, plain = generate(probes)
                self.assertEqual(
                    (chat["finish_reason"], chat["output_tokens"]), ("stop", 1)
                )
                self.assertEqual(
                    (plain["finish_reason"], plain["output_tokens"]), ("length", 3)
                )
