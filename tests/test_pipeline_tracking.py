import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from meftune.configuration.compose import compose_experiment
from meftune.orchestration.plan import build_plan
from meftune.orchestration.tracking import open_run, pipeline_run, stage_summary


class PipelineTrackingTests(unittest.TestCase):
    def test_wandb_sdk_files_are_outside_published_sft_metrics(self):
        from meftune.artifacts.manifest import capture_outputs
        from meftune.orchestration.contracts import StageResult
        from meftune.training.sft.metrics import Metrics

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"WANDB_MODE": "online"}):
            work = Path(tmp).resolve()

            def create_sdk_journal(directory, **kwargs):
                directory.mkdir(parents=True)
                (directory / "latest-run").symlink_to("run-files")
                return MagicMock()

            context = SimpleNamespace(workspace=str(work), run_id="run", stage_id="fit", attempt_id="attempt")
            with patch("meftune.orchestration.tracking.open_run", side_effect=create_sdk_journal):
                metrics = Metrics(MagicMock(), context, "meftune2", True)
            (metrics.root / "metrics.json").write_text("{}")
            output = capture_outputs(work, {"metrics": "metrics"}, StageResult({"metrics": "metrics"}, {}))
            self.assertEqual([e["path"] for e in output["outputs"]["metrics"]["files"]], ["metrics.json"])

    def test_long_stage_keeps_sending_history_without_stage_changes(self):
        repeated = Event()
        sdk = MagicMock()
        sdk.summary = {}

        def observe(row):
            if sdk.log.call_count >= 2 and row["pipeline/heartbeat_unix_s"] > 0:
                repeated.set()

        sdk.log.side_effect = observe
        plan = {"tracking": {"project": "meftune2"}, "stages": []}
        ledger = dict(run_id="trial", plan_fingerprint="plan", code_fingerprint="code",
                      status="running")
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"WANDB_MODE": "online"}),
            patch("meftune.orchestration.tracking.open_run", return_value=sdk),
            patch("meftune.orchestration.tracking.HEARTBEAT_SECONDS", 0.01),
        ):
            with pipeline_run(Path(tmp), plan, ledger):
                self.assertTrue(repeated.wait(2))
                ledger["status"] = "succeeded"
            sdk.finish.assert_called_once_with(exit_code=0)

    def test_all_experiments_default_to_tracking_and_allow_global_opt_out(self):
        for name in (
            "sft_only",
            "evaluate_only",
            "rl_only",
            "registered_trial",
            "registered_full_sft_evaluate",
        ):
            with self.subTest(name=name):
                bound = []
                if name.startswith("registered_"):
                    train = "tune" if name == "registered_trial" else "train"
                    for key in (train, "dev"):
                        bound += [
                            f"artifacts.{key}.manifest=/test/{key}.json",
                            f"artifacts.{key}.digest={'a' * 64}",
                        ]
                    if train == "train":
                        bound.append("_fit.recipe_ref=/test/recipe.json")
                self.assertEqual(
                    build_plan(compose_experiment(name, bound)).tracking,
                    {"project": "meftune2", "enabled": True},
                )
                plan = build_plan(
                    compose_experiment(name, [*bound, "tracking.enabled=false"])
                )
                self.assertFalse(plan.tracking["enabled"])
                self.assertTrue(
                    all(
                        not s.settings["wandb_enabled"]
                        for s in plan.stages
                        if s.kind == "sft"
                    )
                )

    def test_pipeline_logs_aggregate_evaluation_and_resumes_same_identity(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"WANDB_MODE": "online"}),
        ):
            folder = Path(tmp)
            stage = {
                "id": "score",
                "path": "00_score",
                "manifest": {"manifest": "s3://bucket/manifest.json"},
                "attempts": [{"attempt_id": "attempt"}],
                "status": "succeeded",
            }
            root = folder / "00_score/attempts/attempt"
            (root / "metrics").mkdir(parents=True)
            (root / "result.json").write_text(
                json.dumps(
                    {
                        "outputs": {"metrics": {"directory": "metrics"}},
                        "counters": {"draws": 2},
                    }
                )
            )
            (root / "metrics/metrics.json").write_text(
                json.dumps(
                    {"endpoints": [{"accuracy": 0.5, "eligible": 2}], "draws": 2}
                )
            )
            plan = {
                "tracking": {"project": "meftune2"},
                "stages": [{"id": "score", "kind": "evaluate"}],
            }
            ledger = {
                "run_id": "trial",
                "plan_fingerprint": "plan",
                "code_fingerprint": "code",
                "status": "running",
            }
            sdk = MagicMock()
            sdk.summary = {}
            with patch(
                "meftune.orchestration.tracking.open_run", return_value=sdk
            ) as start:
                for _ in range(2):
                    with pipeline_run(folder, plan, ledger) as update:
                        update("stage/score", stage_summary(stage, folder))
                        ledger["status"] = "succeeded"
                self.assertEqual(
                    [c.kwargs["id"] for c in start.call_args_list],
                    ["pipeline-trial"] * 2,
                )
                self.assertEqual(sdk.summary["status"], "succeeded")
                self.assertEqual(
                    sdk.summary["stage/score"]["metrics"]["endpoints"],
                    [{"accuracy": 0.5, "eligible": 2}],
                )
                self.assertEqual(
                    json.loads((folder / "tracking/summary.json").read_bytes()),
                    sdk.summary,
                )
                sdk.finish.assert_called_with(exit_code=0)
                plan["tracking"]["enabled"] = False
                with pipeline_run(folder, plan, ledger) as update:
                    self.assertIsNone(update)
                self.assertEqual(start.call_count, 2)

    def test_auth_outage_creates_syncable_offline_run(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            offline = SimpleNamespace(
                offline=True,
                id="stable-id",
                dir=str(folder / "wandb/offline-run/files"),
            )
            with patch("wandb.init", side_effect=[TimeoutError(), offline]) as init:
                self.assertIs(
                    open_run(folder, project="meftune2", id="stable-id"), offline
                )
            online, backup = init.call_args_list
            self.assertEqual(online.kwargs["id"], backup.kwargs["id"])
            self.assertEqual(backup.kwargs["mode"], "offline")
            self.assertEqual(
                json.loads((folder / "wandb-offline.json").read_bytes())[
                    "sync_directory"
                ],
                str(Path(offline.dir).parent),
            )
