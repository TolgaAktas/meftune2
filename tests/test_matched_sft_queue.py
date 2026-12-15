import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from meftune.artifacts.store import write_json
from meftune.configuration.compose import compose_experiment
from meftune.orchestration.plan import build_plan
from research.nemotron_4b import sft_queue


class MatchedQueueTests(unittest.TestCase):
    def test_declared_cells_and_batches_match_completed_control(self):
        root = Path(sft_queue.__file__).resolve().parents[2]
        queue = yaml.safe_load(Path(sft_queue.__file__).with_suffix(".yaml").read_text())
        common = [f"artifacts.{key}.manifest=s3://bucket/{key}" for key in ("tune", "dev")]
        common += [f'artifacts.{key}.digest="{digit * 64}"' for key, digit in (("tune", "a"), ("dev", "b"))]
        baseline = compose_experiment(queue["experiment"], common + [
            "_fit.sft_config.per_device_train_batch_size=28", "deployment.ec2.effective_batch_examples=224"
        ], root / "configs")
        control = json.loads(json.dumps(asdict(build_plan(baseline))))
        grid = json.loads((root / "research/nemotron_4b/results/qwen35_4b_base_sweep.json").read_bytes())
        for arm in queue["arms"]:
            _, plan = sft_queue.matched_plan(queue, arm, common, root / "configs", control)
            fit = next(s.settings for s in plan.stages if s.kind == "sft")
            args = fit["sft_config"]
            self.assertTrue(fit["checkpoints"]["final_eval_only"])
            self.assertEqual((args["save_strategy"], args["eval_strategy"], fit["convergence_every_steps"]), ("no", "no", 0))
            self.assertEqual(8 * args["gradient_accumulation_steps"] * args["per_device_train_batch_size"], 224)
            if arm["objective"] == "meftune":
                self.assertIn({"scheme": "neftune", **{k: arm[k] for k in ("loss", "alpha", "weight")}},
                              grid["paired_candidates"])
            else:
                self.assertIn(arm["alpha"], grid["neftune_alphas"])

    def test_resume_after_score_upload_failure_never_repeats_training(self):
        from types import SimpleNamespace

        with TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / "base"
            control.mkdir()
            write_json(control / "plan.json", {"fingerprint": "base-plan"})
            write_json(control / "ledger.json", {"status": "succeeded"})
            queue = {"control": "base", "control_fingerprint": "base-plan", "entity": "owner",
                     "expected_step": 224, "arms": [{"id": "first"}, {"id": "second"}]}
            write_json(root / "queue.json", queue)
            write_json(root / "overrides", [])
            launched = []

            def initialize(plan, cfg, name):
                run = root / name
                run.mkdir()
                write_json(run / "ledger.json", {"status": "pending"})
                write_json(run / "plan.json", {"fingerprint": plan.fingerprint})

            def reconcile(run, **kwargs):
                launched.append(run.name)
                write_json(run / "ledger.json", {"status": "succeeded"})

            with patch("sys.argv", ["queue", "--queue", str(root / "queue.json"), "--execute",
                       "--config-dir", directory, "--control", str(control), "--overrides", str(root / "overrides"),
                       "--workspace", str(root / "receipts")]), \
                 patch.object(sft_queue, "matched_plan", side_effect=lambda _, arm, *args: (
                     None, SimpleNamespace(fingerprint=arm["id"]))), \
                 patch.object(sft_queue, "initialize", side_effect=initialize), \
                 patch.object(sft_queue, "reconcile", side_effect=reconcile), \
                 patch("meftune.orchestration.eval_history.publish_evaluation",
                       side_effect=[ConnectionError(), {"owner/first": [224]}, {"owner/second": [224]}]) as publish:
                with self.assertRaises(ConnectionError):
                    sft_queue.main()
                self.assertEqual(launched, ["first"])
                sft_queue.main()
                sft_queue.main()
                self.assertEqual(launched, ["first", "second"])
                self.assertEqual(publish.call_count, 3)
