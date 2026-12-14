import json
import unittest
from contextlib import nullcontext
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from meftune.configuration.compose import compose_experiment
from meftune.orchestration.contracts import ArtifactInput, StageInputs


@unittest.skipUnless(
    find_spec("trl") and find_spec("math_verify"), "install the SFT and grading extras"
)
class DecodeTests(unittest.TestCase):
    def test_assistant_boundary_stops_only_chat_generation(self):
        from test_objective_trainer import TrainerTests

        from meftune.stages.infer import chat_end_token, prepare_request

        with TemporaryDirectory() as tmp:
            _model, tokenizer, _, _ = TrainerTests().fixture(tmp)
            tokenizer.add_special_tokens({"additional_special_tokens": ["<turn>"]})
            turn = tokenizer.convert_tokens_to_ids("<turn>")
            template = "{% for m in messages %}{{ m.content }}{% endfor %}"
            for suffix in ("", "<turn> text", "b"):
                tokenizer.chat_template = template + suffix
                self.assertIsNone(chat_end_token(tokenizer))
            tokenizer.chat_template = template + "<turn>\n"
            self.assertEqual(chat_end_token(tokenizer), turn)

            for prompt, stop_ids in [
                ([{"role": "user", "content": "a"}], [0, turn]),
                ("a", [0]),
            ]:
                request = prepare_request(
                    tokenizer,
                    SimpleNamespace(prompt=prompt, stop=["END"]),
                    0.7,
                    0.85,
                    17,
                    3,
                    [0, 0],
                    turn,
                    {"top_k": 25, "min_p": 0.1, "repetition_penalty": 1.05},
                )
                self.assertEqual(
                    request["sampling"],
                    {
                        "temperature": 0.7,
                        "top_p": 0.85,
                        "max_tokens": 3,
                        "seed": 17,
                        "top_k": 25,
                        "min_p": 0.1,
                        "repetition_penalty": 1.05,
                        "ignore_eos": True,
                        "stop_token_ids": stop_ids,
                        "stop": ["END"],
                        "include_stop_str_in_output": False,
                        "skip_special_tokens": True,
                    },
                )
                self.assertEqual(
                    request["ids"], [1, turn] if isinstance(prompt, list) else [1]
                )

    def test_retry_decode_grade_and_reconcile(self):
        from test_objective_trainer import TrainerTests

        from meftune.data_mixture.math_grading import MathConfig
        from meftune.stages import infer
        from meftune.stages.evaluate import Evaluate

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdl, tok, _, _ = TrainerTests().fixture(root)
            tok.chat_template = "{{ 'a' }}"
            tok.save_pretrained(root / "hf")
            mdl.save_pretrained(root / "hf")
            dataset = root / "examples.jsonl"
            dataset.write_text(
                "".join(
                    json.dumps(
                        {"problem": f"Question {n}", "answer": "5", "unique_id": str(n)}
                    )
                    + "\n"
                    for n in range(3)
                )
            )
            cfg = compose_experiment("evaluate_only")
            cfg.model.source = str(root / "hf")
            cfg.model.revision = None
            stage = cfg.stages[0]
            stage.shard_size = 1
            stage.max_new_tokens = 2
            stage.use_cpu = True
            data = MathConfig(
                _target_="meftune.data_mixture.math500.Math500",
                dataset_path="json",
                hf_split="train",
                hf_kwargs={"data_files": str(dataset)},
                supported_stages=["evaluate"],
            )
            inputs = StageInputs(
                {
                    "tasks": [{"settings": asdict(data)}],
                    "models": [{"settings": asdict(cfg.model)}],
                },
                {},
            )

            def ctx(name, attempt):
                path = root / "run" / name / "attempts" / attempt
                path.mkdir(parents=True)
                return SimpleNamespace(workspace=str(path), stage=stage)

            row = {
                "completion": "5",
                "output_tokens": 1,
                "input_tokens": 1,
                "finish_reason": "stop",
            }
            failed = Mock(side_effect=[[row], OSError("injected")])
            with (
                patch.object(infer, "open_engine", return_value=nullcontext(failed)),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                infer.Infer().run(ctx("00_decode", "one"), inputs)
            context = ctx("00_decode", "two")
            gen = Mock(side_effect=lambda requests: [row for _ in requests])
            with patch.object(infer, "open_engine", return_value=nullcontext(gen)):
                result = infer.Infer().run(context, inputs)
                self.assertEqual(gen.call_count, 2)
            self.assertEqual(result.counters["reused_rows"], 1)
            self.assertEqual(result.counters["newly_decoded_output_tokens"], 2)
            with patch.object(
                infer,
                "open_engine",
                side_effect=AssertionError("loaded cached checkpoint"),
            ):
                cached = infer.Infer().run(ctx("00_decode", "cached"), inputs)
                self.assertEqual(cached.counters["reused_rows"], 3)
                self.assertEqual(cached.counters["output_tokens_per_second"], 0.0)
            stage.shard_size = 3
            stage.decoding.sampled.enabled = True
            stage.decoding.sampled.temperatures = [0.7]
            stage.decoding.sampled.draws_per_prompt = 2
            with patch.object(infer, "open_engine", return_value=nullcontext(gen)):
                gen.reset_mock()
                infer.Infer().run(ctx("00_decode", "sampled"), inputs)
                batches = [call.args[0] for call in gen.call_args_list]
                self.assertEqual([len(batch) for batch in batches], [3, 3, 3])
                self.assertEqual(
                    [batch[0]["sampling"]["temperature"] for batch in batches],
                    [0, 0.7, 0.7],
                )
                self.assertEqual(
                    len({r["sampling"]["seed"] for batch in batches for r in batch}), 9
                )
            distributed = ctx("distributed_decode", "one")
            seeds_by_rank = []
            for rank in [1, 0]:
                state = SimpleNamespace(
                    num_processes=2,
                    process_index=rank,
                    is_main_process=rank == 0,
                    wait_for_everyone=lambda: None,
                )
                gen.reset_mock()
                with (
                    patch("accelerate.PartialState", return_value=state),
                    patch.object(infer, "open_engine", return_value=nullcontext(gen)),
                ):
                    infer.Infer().run(distributed, inputs)
                seeds_by_rank.append(
                    {
                        r["sampling"]["seed"]
                        for call in gen.call_args_list
                        for r in call.args[0]
                    }
                )
            self.assertEqual(sorted(map(len, seeds_by_rank)), [3, 6])
            self.assertTrue(seeds_by_rank[0].isdisjoint(seeds_by_rank[1]))
            manifest = json.loads(
                (Path(distributed.workspace) / "predictions/manifest.json").read_bytes()
            )
            self.assertEqual(manifest["rows"], 9)
            predictions = Path(context.workspace) / result.outputs["predictions"]
            scoring = StageInputs(
                {"tasks": inputs.bindings["tasks"]},
                {
                    "predictions": [
                        ArtifactInput("predictions", "m", "d", str(predictions))
                    ]
                },
            )
            ev = ctx("01_eval", "one")
            Evaluate().run(ev, scoring)
            summary = json.loads(
                (Path(ev.workspace) / "metrics/metrics.json").read_text()
            )
            self.assertEqual(summary["draws"], 3)
            self.assertEqual(summary["endpoints"][0]["eligible"], 3)
            self.assertGreaterEqual(summary["endpoints"][0]["correct"], 1)
            manifest = json.loads((predictions / "manifest.json").read_text())
            del manifest["shards"][next(iter(manifest["shards"]))]
            (predictions / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Missing evaluation draws"):
                Evaluate().run(ctx("01_eval", "two"), scoring)


@unittest.skipUnless(find_spec("numpy"), "install inputs extra")
class ReportTests(unittest.TestCase):
    def test_known_effect_intervals_missing_pairs_and_margin(self):
        from meftune.stages.report import paired_report

        rows = [
            {"arm": arm, "problem_id": g, "seed": s, "accuracy": float(arm == "m")}
            for s in [11, 23]
            for g in ["a", "b"]
            for arm in ["m", "a", "b"]
        ]
        report = paired_report(rows, "m", ["a", "b"], replicates=200, margin_pp=2)
        self.assertEqual(report["comparisons"][0]["ci95_pp"], [100.0, 100.0])
        self.assertTrue(report["comparisons"][0]["noninferior"])
        self.assertFalse(
            paired_report(rows, "a", ["m"], replicates=200, margin_pp=2)["comparisons"][
                0
            ]["noninferior"]
        )
        self.assertEqual(
            paired_report(rows, "a", ["b"], replicates=200)["comparisons"][0][
                "difference_pp"
            ],
            0.0,
        )
        with self.assertRaisesRegex(ValueError, "Missing paired"):
            paired_report(rows[:-1], "m", ["b"])
