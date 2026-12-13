import json
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from meftune.configuration.compose import compose_experiment
from meftune.orchestration.contracts import ArtifactInput, StageInputs


@unittest.skipUnless(
    find_spec("trl") and find_spec("math_verify"), "install the SFT and grading extras"
)
class DecodeTests(unittest.TestCase):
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

            original = infer.decode
            with patch.object(
                infer,
                "decode",
                side_effect=[
                    {
                        "completion": "5",
                        "output_tokens": 1,
                        "input_tokens": 1,
                        "finish_reason": "stop",
                    },
                    OSError("injected"),
                ],
            ), self.assertRaisesRegex(OSError, "injected"):
                infer.Infer().run(ctx("00_decode", "one"), inputs)
            context = ctx("00_decode", "two")
            with patch.object(infer, "decode", wraps=original) as gen:
                result = infer.Infer().run(context, inputs)
                self.assertEqual(gen.call_count, 2)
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
