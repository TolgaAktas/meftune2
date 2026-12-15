"""Offline CPU smoke test through all five stages of the SFT evaluation pipeline."""

import json
import os
import shlex
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meftune.configuration.compose import compose_experiment
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize
from meftune.orchestration.plan import build_plan
from meftune.studies.optimize import read_output


def save_tiny_model(path, *, llama=False):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen3_5ForCausalLM,
        Qwen3_5TextConfig,
    )

    words = [
        "<unk>",
        "<pad>",
        "<eos>",
        "<|im_start|>user",
        "<|im_start|>assistant",
        "Compute",
        "problem",
        "from",
        "math",
        "42",
        *map(str, range(11)),
    ]
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.role == 'assistant' %}{% generation %}"
        "{{ m.reasoning_content + ' ' + m.content + ' <eos> ' }}{% endgeneration %}"
        "{% else %}{{ m.content + ' ' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    config = Qwen3_5TextConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        max_position_embeddings=128,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        if llama:
            # The macOS CPU wheel has native Llama kernels. The hybrid Qwen fixture is
            # exercised separately through the same export, batching, and grading code.
            from transformers import LlamaConfig, LlamaForCausalLM

            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(vocab),
                    hidden_size=128,
                    intermediate_size=192,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=128,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    bos_token_id=None,
                )
            )
        else:
            model = Qwen3_5ForCausalLM(config)
        model.save_pretrained(path)
    tokenizer.save_pretrained(path)


@unittest.skipUnless(
    find_spec("trl") and find_spec("math_verify"), "install the SFT and grading extras"
)
class PipelineSmokeTests(unittest.TestCase):
    def test_train_export_decode_grade(self):
        self.check_pipeline()

    def test_final_eval_only_releases_weights_after_scoring(self):
        self.check_pipeline(final_eval_only=True)

    def test_wait_for_public_scores_before_releasing_tuning_weights(self):
        self.check_pipeline(final_eval_only=True, public=True)

    @unittest.skipUnless(
        os.environ.get("MEFTUNE_TEST_CPU_VLLM_PYTHON"), "provide a vLLM CPU interpreter"
    )
    def test_train_export_and_grade_with_native_vllm(self):
        self.check_pipeline(cpu_engine=os.environ["MEFTUNE_TEST_CPU_VLLM_PYTHON"])

    def check_pipeline(self, cpu_engine=None, final_eval_only=False, public=False):
        from test_curate import example

        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "HF_HUB_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "WANDB_MODE": "disabled",
                    "OMP_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            ),
        ):
            root = Path(tmp).resolve()
            save_tiny_model(root / "model", llama=bool(cpu_engine))
            samples = root / "math.jsonl"
            samples.write_text(
                "".join(json.dumps(example(i, "math")) + "\n" for i in range(8))
            )
            cfg = compose_experiment("sft_evaluate")
            cfg.run_root = str(root / "runs")
            cfg.model.source, cfg.model.revision, cfg.model.local_files_only = (
                str(root / "model"),
                None,
                True,
            )
            (source,) = cfg.mixtures["sft"].sources
            source.dataset_path = "json"
            source.hf_kwargs = {"data_files": str(samples)}
            source.split_ratios = [0.75, 0.25]
            stages = {s.kind: s for s in cfg.stages}
            fit, decode = stages["sft"], stages["infer"]
            fit.resources.nodes = decode.resources.nodes = 1
            fit.attention_backend = "eager"
            fit.wandb_enabled = False
            fit.inputs["validation"] = fit.inputs["data"]
            fit.convergence_every_steps = 0 if final_eval_only else 1
            if final_eval_only:
                fit.checkpoints["final_eval_only"] = True
                if public:
                    fit.checkpoints["public_reference"] = "public-baseline"
            fit.convergence_panel_size = 2
            fit.sft_config = {
                "use_cpu": True,
                "bf16": False,
                "max_length": 128,
                "num_train_epochs": 1,
                "train_sampling_strategy": "sequential",
                "per_device_train_batch_size": 3,
                "report_to": "none",
                "save_strategy": "no",
                "gradient_checkpointing": False,
                "disable_tqdm": True,
            }
            decode.use_cpu, decode.max_new_tokens, decode.dtype = True, 2, "float32"
            if cpu_engine:
                decode.engine_python = cpu_engine
            else:
                fixture = Path(__file__).parent / "fixtures" / "vllm_cpu_double.py"
                launcher = root / "cpu-test-python"
                command = shlex.join([sys.executable, str(fixture.resolve())])
                launcher.write_text("#!/bin/sh\nshift\nexec " + command + ' "$@"\n')
                launcher.chmod(0o755)
                decode.engine_python = str(launcher)
            run = initialize(build_plan(cfg), cfg, "smoke")
            ledger = reconcile(run, retry_failed=False)
            self.assertEqual([s["status"] for s in ledger["stages"]], ["succeeded"] * 5)
            fit_metrics = read_output(ledger, fit.id, "metrics", "metrics.json")
            self.assertEqual(fit_metrics["step"], 2)
            if final_eval_only:
                self.assertFalse(list(run.rglob("convergence.json")))
                self.assertFalse(list(run.rglob("checkpoint_jobs")))
                self.assertFalse(list(run.rglob("optimizer.pt")))
                self.assertEqual(fit_metrics["examples_per_epoch"], 6)
            else:
                curve = read_output(ledger, fit.id, "metrics", "convergence.json")
                self.assertTrue(curve["complete"])
                self.assertEqual(curve["training_overlap"], 2)
                self.assertEqual([p["examples"] for p in curve["points"]], [0, 3, 6])
                self.assertGreater(
                    curve["points"][-1]["input_tokens"], curve["points"][1]["input_tokens"]
                )
            index = read_output(ledger, fit.id, "checkpoint_index", "index.json")
            (checkpoint,) = index["checkpoints"]
            if final_eval_only:
                self.assertNotIn("native", checkpoint)
                manifest = Path(checkpoint["model"]["manifest"])
                self.assertTrue(manifest.is_file())
                if public:
                    from meftune.artifacts.tuning_weights import release_evaluated_weights
                    plan = json.loads((run / "plan.json").read_bytes())
                    with self.assertRaisesRegex(ValueError, "another checkpoint"):
                        release_evaluated_weights(run, plan, ledger, public_checkpoint="wrong")
                    self.assertTrue((manifest.parent / "files").is_dir())
                    release_evaluated_weights(run, plan, ledger, public_checkpoint=checkpoint["model"]["digest"])
                self.assertFalse((manifest.parent / "files").exists())
                self.assertEqual(reconcile(run, retry_failed=False)["status"], "succeeded")
            predictions = read_output(ledger, decode.id, "predictions", "manifest.json")
            self.assertEqual(predictions["models"], [checkpoint["model"]["digest"]])
            self.assertEqual(predictions["rows"], 2)
            self.assertEqual(predictions["engine"]["name"], "vllm")
            self.assertGreater(predictions["newly_decoded_output_tokens"], 0)
            scores = read_output(
                ledger, stages["evaluate"].id, "metrics", "metrics.json"
            )
            self.assertEqual(scores["draws"], 2)
            (endpoint,) = scores["endpoints"]
            self.assertEqual(endpoint["eligible"], 2)
