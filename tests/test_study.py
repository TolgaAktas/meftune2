import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from meftune.configuration.compose import compose_experiment
from meftune.studies.optimize import apply_recipe, candidates, study


@unittest.skipUnless(find_spec("optuna"), "install meftune[study]")
class StudyTests(unittest.TestCase):
    def test_selected_candidate_counts_once_toward_the_full_study(self):
        arms = candidates(
            {
                "noise_schemes": ["neftune"],
                "ties": ["centered_logit_l2"],
                "neftune_alphas": [5],
                "strengths": [{"alpha": 5, "gradient_ratio": 0.1}],
            }
        )
        calls = []

        def execute(n, candidate):
            self.assertEqual(candidate, arms[n])
            calls.append(n)
            return {
                "accuracy": 0.5,
                "validation_nll": 1.0,
                "gpu_hours": 1.0,
                "eligible": 10,
                "weight": 0.2 if candidate["ratio"] else 0,
            }

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = study(root, {}, arms, execute, candidate_index=2)
            self.assertEqual(result["candidate"], arms[2])
            self.assertFalse((root / "selection.json").exists())
            self.assertEqual(study(root, {}, arms, execute, candidate_index=2), result)
            winners = study(root, {}, arms, execute)
            self.assertIn("meftune", winners)
            self.assertEqual(study(root, {}, arms, execute, candidate_index=2), result)
            self.assertEqual(calls, [2, 0, 1])
            self.assertEqual(
                json.loads((root / "selection.json").read_bytes()), winners
            )

    def test_interrupt_resume_selection_and_recipe_reuse(self):
        grid = {
            "noise_schemes": ["neftune"],
            "ties": ["jsd"],
            "neftune_alphas": [2, 5],
            "strengths": [
                {"alpha": 2, "gradient_ratio": 0.1},
                {"alpha": 5, "gradient_ratio": 1},
            ],
        }
        arms = candidates(grid)
        completed = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def execute(n, candidate):
                if n == 2 and len(completed) == 2:
                    completed.append("interrupted")
                    raise RuntimeError("test interruption")
                completed.append(n)
                return {
                    "accuracy": 0.5,
                    "validation_nll": float(n % 2),
                    "gpu_hours": float(n),
                    "eligible": 12,
                    "weight": 0.25 if candidate["loss"] != "none" else 0,
                }

            with self.assertRaisesRegex(RuntimeError, "interruption"):
                study(root, {"split": "shared"}, arms, execute)
            winners = study(root, {"split": "shared"}, arms, execute)
            self.assertEqual(completed, [0, 1, "interrupted", 2, 3, 4])
            self.assertEqual(study(root, {"split": "shared"}, arms, execute), winners)
            fit = compose_experiment("sft_only").stages[-1]
            fit.recipe_ref = str(root / "recipes" / (winners["meftune"] + ".json"))
            apply_recipe(fit)
            self.assertIsNone(fit.gradient_ratio)
            self.assertEqual(
                (fit.objective.tying.loss, fit.objective.tying.weight), ("jsd", 0.25)
            )
            self.assertEqual(json.loads(Path(fit.recipe_ref).read_text())["trial"], 4)
            with self.assertRaisesRegex(ValueError, "different data"):
                study(root, {"split": "other"}, arms, execute)


@unittest.skipUnless(find_spec("trl"), "install meftune[sft]")
class CalibrationTests(unittest.TestCase):
    def test_fixed_lambda_measured_before_update(self):
        from statistics import median

        import torch
        from test_objective_trainer import TrainerTests

        from meftune.training.sft.calibration import calibrate, validation_nll
        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        with TemporaryDirectory() as tmp:
            model, tok, data, args = TrainerTests().fixture(tmp)
            obj = compose_experiment("sft_only").stages[-1].objective
            obj.tying.loss = "jsd"
            trainer = ObjectiveSFTTrainer.for_prepared(
                model, data, tok, args, objective=obj
            )
            before = [p.detach().clone() for p in trainer.model.parameters()]
            report = calibrate(trainer, data, 0.1, 2)
            self.assertAlmostEqual(
                report["weight"], median(b["lambda"] for b in report["batches"])
            )
            self.assertGreater(validation_nll(trainer, data), 0.0)
            for p, b in zip(model.parameters(), before, strict=True):
                torch.testing.assert_close(p, b)
                self.assertIsNone(p.grad)
