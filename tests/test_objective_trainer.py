import unittest
from copy import deepcopy
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(find_spec("trl"), "install meftune[sft]")
class TrainerTests(unittest.TestCase):
    def fixture(self, tmp):
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from trl import SFTConfig

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<eos>": 0, "a": 1, "b": 2, "c": 3})),
            pad_token="<eos>",
            eos_token="<eos>",
        )
        dataset = Dataset.from_list(
            [
                {
                    "sample_id": f"i{i}",
                    "input_ids": ids,
                    "length": len(ids),
                    "spans": [],
                    "assistant_masks": [False] + [True] * (len(ids) - 1),
                    "completion_start": 1,
                }
                for i, ids in enumerate([[1, 2, 0], [2, 0], [1, 2, 3, 0], [1, 3, 0]])
            ]
        )
        args = SFTConfig(
            output_dir=str(tmp),
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            per_device_train_batch_size=2,
            max_steps=1,
            learning_rate=0.002,
            save_strategy="no",
            disable_tqdm=True,
        )
        torch.manual_seed(3)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=4,
                n_embd=8,
                n_layer=1,
                n_head=1,
                n_positions=16,
                resid_pdrop=0,
                attn_pdrop=0,
                embd_pdrop=0,
                pad_token_id=0,
                eos_token_id=0,
                bos_token_id=None,
            )
        )
        return model, tokenizer, dataset, args

    def test_all_arm_calls_and_clean_gradient(self):
        import torch

        from meftune.configuration.compose import compose_experiment
        from meftune.objectives import objective
        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        with TemporaryDirectory() as tmp:
            model, tok, data, args = self.fixture(tmp)
            for arm, passes, noises, ties in [
                ("plain_sft", 1, 0, 0),
                ("neftune_sft", 1, 1, 0),
                ("two_view_untied", 2, 2, 0),
                ("meftune", 2, 2, 1),
            ]:
                cfg = (
                    compose_experiment("sft_only", [f"meftune@_fit.objective={arm}"])
                    .stages[-1]
                    .objective
                )
                trainer = ObjectiveSFTTrainer.for_prepared(
                    deepcopy(model),
                    data,
                    tok,
                    deepcopy(args),
                    objective=cfg,
                    chunk_size=16,
                )
                batch = trainer.data_collator([data[0], data[1]])
                with (
                    patch.object(
                        trainer.model.base_model,
                        "forward",
                        wraps=trainer.model.base_model.forward,
                    ) as fw,
                    patch.object(
                        objective, "perturb", wraps=objective.perturb
                    ) as noise,
                    patch.object(
                        objective, "tie_rows", wraps=objective.tie_rows
                    ) as tie,
                ):
                    loss = trainer.compute_loss(trainer.model, batch)
                    self.assertEqual(
                        (fw.call_count, noise.call_count, tie.call_count),
                        (passes, noises, ties),
                    )
                loss.backward()
                if arm == "plain_sft":
                    original = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    torch.testing.assert_close(loss, original.loss)
                    original.loss.backward()
                    for p, q in zip(
                        model.parameters(), trainer.model.parameters(), strict=True
                    ):
                        torch.testing.assert_close(p.grad, q.grad)
                else:
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in trainer.model.parameters()
                            if p.grad is not None
                        )
                    )

    def test_accumulated_update_matches_single_batch(self):
        import torch

        from meftune.configuration.compose import compose_experiment
        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        with TemporaryDirectory() as tmp:
            model, tok, data, args = self.fixture(tmp)
            cfg = compose_experiment("sft_only").stages[-1].objective
            cfg.noise.alpha = 0
            updated = []
            for batch, ga in [(4, 1), (2, 2)]:
                arm = deepcopy(args)
                arm.per_device_train_batch_size = batch
                arm.gradient_accumulation_steps = ga
                trainer = ObjectiveSFTTrainer.for_prepared(
                    deepcopy(model), data, tok, arm, objective=cfg, chunk_size=2
                )
                trainer.train()
                updated.append(trainer.model)
            for p, q in zip(
                updated[0].parameters(), updated[1].parameters(), strict=True
            ):
                torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)

    def test_long_chunked_heads_against_dense_gradients(self):
        import torch

        from meftune.configuration.compose import compose_experiment
        from meftune.objectives.objective import head_terms
        from meftune.objectives.tying import tie_rows

        settings = compose_experiment("sft_only").stages[-1].objective
        for kind in ("raw_logit_l2", "centered_logit_l2", "centered_cosine", "jsd"):
            settings.tying.loss = kind
            x, y = [
                torch.randn(1, 16384, 4, dtype=torch.float64, requires_grad=True)
                for _ in range(2)
            ]
            head = torch.nn.Linear(4, 7, bias=False, dtype=torch.float64)
            labels = torch.arange(16384) % 7
            labels[::3] = -100
            mask = (torch.arange(16384) % 2) == 0
            sums = head_terms(head, [x, y], labels, mask, settings, 512)
            a, b = head(x).squeeze(0), head(y).squeeze(0)
            ce = (
                sum(
                    torch.nn.functional.cross_entropy(v, labels, reduction="sum")
                    for v in (a, b)
                )
                / 2
            )
            tie = tie_rows(a, b, kind)[mask].sum()
            torch.testing.assert_close(sums[:2], torch.stack([ce, tie]))
            for p, q in zip(
                torch.autograd.grad(sums[:2].sum(), (x, y, head.weight)),
                torch.autograd.grad(ce + tie, (x, y, head.weight)),
                strict=True,
            ):
                torch.testing.assert_close(p, q)

    def test_sft_stage_reloads_final_export(self):
        from dataclasses import asdict
        from pathlib import Path
        from types import SimpleNamespace

        import pyarrow as pa
        import pyarrow.parquet as pq
        from hydra.utils import get_class
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from meftune.configuration.compose import compose_experiment
        from meftune.orchestration.contracts import STAGES, ArtifactInput, StageInputs

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, tok, data, _ = self.fixture(root)
            tok.chat_template = "{{ messages[0]['content'] }}"
            initial = root / "base"
            model.save_pretrained(initial)
            tok.save_pretrained(initial)
            prepared = root / "data"
            prepared.mkdir()
            pq.write_table(
                pa.Table.from_pylist(data.to_list()), prepared / "documents.parquet"
            )
            exp = compose_experiment("sft_only")
            exp.model.source = str(initial)
            exp.model.revision = None
            stage = exp.stages[-1]
            stage.attention_backend = "eager"
            stage.wandb_enabled = False
            stage.sft_config = {
                "use_cpu": True,
                "bf16": False,
                "report_to": "none",
                "max_steps": 2,
                "gradient_checkpointing": False,
                "save_strategy": "steps",
                "save_steps": 1,
                "disable_tqdm": True,
            }
            stage.checkpoints["hf"]["pin_steps"] = [1]
            work = root / "run" / "02_fit" / "attempts" / "one"
            work.mkdir(parents=True)
            context = SimpleNamespace(
                workspace=str(work),
                stage=stage,
                stage_id=stage.id,
                run_id="run",
                attempt_id="one",
            )
            inputs = StageInputs(
                {"model": [{"settings": asdict(exp.model)}]},
                {
                    "data": [
                        ArtifactInput("prepared_sft", "data", "d" * 64, str(prepared))
                    ]
                },
            )
            result = get_class(STAGES["sft"].handler)().run(context, inputs)
            from meftune.artifacts.manifest import materialize

            final = root / "reload"
            materialize(result.outputs["final_model"], final)
            self.assertEqual(AutoTokenizer.from_pretrained(final).pad_token_id, 0)
            self.assertEqual(
                AutoModelForCausalLM.from_pretrained(final).config.vocab_size, 4
            )
            self.assertTrue((work / "metrics/metrics.json").is_file())
            import json

            metric = json.loads(
                (work / "metrics/training.jsonl").read_text().splitlines()[-1]
            )
            self.assertEqual(metric["physical_tokens"], 2 * metric["input_tokens"])
            self.assertGreater(metric["entropy_nats"], 0)
            self.assertGreater(metric["embedding_noise_rms"], 0)

            import torch

            from meftune.artifacts.manifest import ArtifactRef
            from meftune.configuration.schema import NativeRequirement

            entries = json.loads((work / "checkpoint_index/index.json").read_text())[
                "checkpoints"
            ]
            self.assertEqual([e["step"] for e in entries], [1, 2])
            previous = root / "hf1"
            materialize(ArtifactRef(**entries[0]["model"]), previous)
            first = AutoModelForCausalLM.from_pretrained(previous)
            last = AutoModelForCausalLM.from_pretrained(final)
            self.assertFalse(
                all(
                    torch.equal(a, b)
                    for a, b in zip(first.parameters(), last.parameters(), strict=True)
                )
            )
            native = root / "native"
            materialize(ArtifactRef(**entries[0]["native"]), native)
            meta = json.loads((native / "meftune/checkpoint.json").read_text())
            exp.model.source = str(native)
            exp.model.intent = "resume"
            exp.model.native = NativeRequirement(
                "sft", context.run_id, context.stage_id, meta["compatibility_digest"]
            )
            retry = work.parent / "two"
            retry.mkdir()
            context.workspace = str(retry)
            context.attempt_id = "two"
            inputs.bindings["model"][0]["settings"] = asdict(exp.model)
            resumed = get_class(STAGES["sft"].handler)().run(context, inputs)
            materialize(resumed.outputs["final_model"], root / "restored")
            for a, b in zip(
                last.parameters(),
                AutoModelForCausalLM.from_pretrained(root / "restored").parameters(),
                strict=True,
            ):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
