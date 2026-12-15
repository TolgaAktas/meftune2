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
from meftune.orchestration.run_labels import experiment_labels, pipeline_labels


class PipelineTrackingTests(unittest.TestCase):
    def test_committed_score_replays_failed_training_history_publication(self):
        plan = {"tracking": {"project": "meftune2"}, "stages": [
            {"id": "fit", "kind": "sft"}, {"id": "score", "kind": "evaluate"}]}
        ledger = dict(run_id="trial", plan_fingerprint="p", code_fingerprint="c", status="running")
        sdk = MagicMock(entity="owner", offline=False)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"WANDB_MODE": "online"}), \
                patch("meftune.orchestration.tracking.open_run", return_value=sdk), \
                patch("meftune.orchestration.tracking.subprocess.run") as publish:
            root = Path(tmp)
            pending = root / "tracking/eval-history-score-pending.json"
            with pipeline_run(root, plan, ledger) as update:
                update("stage/score", {"status": "running"})
                publish.assert_not_called()
                publish.return_value.returncode = 1
                update("stage/score", {"status": "succeeded"})
                command = json.loads(pending.read_bytes())["command"]
                self.assertEqual(command[-4:], ["--stage", "score", "--entity", "owner"])
                publish.return_value.returncode = 0
                update("stage/score", {"status": "succeeded"})
                self.assertFalse(pending.exists())

    def test_benchmark_labels_compose_through_hydra_and_distinguish_stage(self):
        from dataclasses import asdict

        bound = [f"artifacts.{key}.{field}={value}" for key in ("tune", "dev")
                 for field, value in (("digest", "a" * 64), ("manifest", "/test/artifact.json"))]
        plan = asdict(build_plan(compose_experiment("registered_plain_sft", [*bound,
                     "tracking.name_suffixes=[Nemotron Math 50k,replicate 2]"])))
        pipeline = pipeline_labels(plan)
        common = "Benchmark | Qwen3.5-4B-Base | Plain SFT | B48 | Nemotron Math 50k | replicate 2"
        self.assertEqual(pipeline["name"], common + " | Pipeline")
        self.assertIn("dataset:nemotron-math", pipeline["tags"])
        fit = next(s for s in plan["stages"] if s["kind"] == "sft")
        training = experiment_labels(plan["tracking"], "sft", [fit], model="Qwen/Qwen3.5-4B-Base",
                                     deployment=plan["deployment"], stage_id="fit", attempt="a-r1")
        self.assertEqual(training["name"], common + " | Training (restart 1)")
        self.assertIn("role:sft", training["tags"])
        self.assertNotIn("role:pipeline", training["tags"])

    def test_worker_request_carries_custom_labels_and_accepts_older_plans(self):
        from meftune.orchestration.controller import worker_request

        ledger = {"stages": [], "run_id": "r", "plan_fingerprint": "p", "code_fingerprint": "c", "store_root": "/tmp"}
        spec = {"id": "fit", "kind": "sft", "inputs": {}}
        plan = {"tracking": {"project": "meftune2", "tags": ["benchmark"]}}
        request = worker_request(plan, ledger, spec, "attempt")
        self.assertEqual(request["tracking_labels"], {"tags": ["benchmark"]})
        del plan["tracking"]["tags"]
        self.assertNotIn("tracking_labels", worker_request(plan, ledger, spec, "attempt"))

    def test_sweep_labels_only_show_active_axes(self):
        obj = {"num_views": 1, "noise": {"scheme": "neftune", "alpha": 5.0},
               "tying": {"loss": "none", "weight": 0.0}}
        settings = {"objective": obj}
        def label():
            return experiment_labels({"tags": ["role:sft"]}, "sft", [{"kind":"sft", "settings":settings}])
        self.assertEqual(label()["name"], "NEFTune | neftune α=5 | Training")
        self.assertEqual(label()["tags"].count("role:sft"), 1)
        obj["num_views"] = 2
        self.assertIn("Two-view CE", label()["name"])
        obj["tying"] = {"loss":"jsd", "weight":0.125}
        self.assertIn("jsd λ=0.125", label()["name"])
        settings["gradient_ratio"] = 0.1
        self.assertIn("jsd r=0.1", label()["name"])
        settings["recipe_ref"] = "/test/recipe.json"
        self.assertNotIn("jsd", label()["name"])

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
