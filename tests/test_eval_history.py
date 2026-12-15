import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from meftune.artifacts.store import write_json
from meftune.orchestration.eval_history import AXIS, POINT, history_row, publish_evaluation, publish_run


class EvalHistoryTests(unittest.TestCase):
    def test_resumes_existing_id_in_step_order_and_deduplicates_on_replay(self):
        path = "owner/project/group-fit-attempt"
        remote = MagicMock(group="group", job_type="sft", path=path.split("/"))
        history = []
        def scan(keys, use_cache=True):
            self.assertFalse(use_cache)
            return [{}, *({POINT: point[POINT]} for point in history)]

        remote.scan_history = scan
        remote.history.return_value = []  # Older points can be absent from a sample.
        row = {"source_id": "math/dev", "decoding_profile": "greedy", "draws": 10, "eligible": 8,
               "correct": 4, "accuracy": .5}
        points = [history_row("score", step, str(step), [row], "panel") for step in (224, 100)]
        with TemporaryDirectory() as tmp, patch("wandb.Api") as api, patch("wandb.init") as start:
            api.return_value.run.return_value = remote
            sdk = start.return_value.__enter__.return_value
            sdk.log.side_effect = history.append
            for _ in range(2):
                publish_run(path, "group", points, Path(tmp))
            self.assertEqual([p[AXIS] for p in history], [100, 224])
            self.assertEqual(history[0]["eval/score/math%2Fdev/greedy/eligible"], 8)
            self.assertEqual(start.call_count, 1)
            self.assertEqual((start.call_args.kwargs["id"], start.call_args.kwargs["resume"]),
                             ("group-fit-attempt", "must"))
            sdk.define_metric.assert_any_call("eval/*", step_metric=AXIS)
            remote.group = "unrelated"
            with self.assertRaisesRegex(ValueError, "outside"):
                publish_run(path, "group", points, Path(tmp))

    def test_recent_history_confirms_upload_while_full_scan_lags(self):
        path = "owner/project/group-fit-attempt"
        remote = MagicMock(group="group", job_type="sft", path=path.split("/"))
        remote.scan_history = lambda keys: []  # Earlier W&B client without a disk cache.
        point = history_row("score", 224, "final", [], "panel")
        remote.history.side_effect = [[], [], [point], [point]]
        with TemporaryDirectory() as tmp, patch("wandb.Api") as api, patch("wandb.init") as start, \
                patch("meftune.orchestration.eval_history.sleep") as wait:
            api.return_value.run.return_value = remote
            for _ in range(2):
                publish_run(path, "group", [point], Path(tmp))
            start.return_value.__enter__.return_value.log.assert_called_once_with(point)
            wait.assert_called_once()

    def test_replay_verifies_point_in_its_numeric_series_before_upload(self):
        path = "owner/project/group-fit-attempt"
        remote = MagicMock(group="group", job_type="sft", path=path.split("/"))
        metric = "eval/judge/nemotron/fable-xhigh/correct"
        point = history_row("judge", 224, "final", [
            {"source_id": "nemotron", "decoding_profile": "fable-xhigh", "correct": 161}], "panel")
        remote.scan_history.return_value = []
        remote.history.side_effect = lambda keys, pandas: [point] if keys == [metric, POINT] else []
        with TemporaryDirectory() as tmp, patch("wandb.Api") as api, patch("wandb.init") as start:
            api.return_value.run.return_value = remote
            publish_run(path, "group", [point], Path(tmp))
            start.assert_not_called()

    def test_external_score_routes_only_matching_checkpoints_and_correct_generation(self):
        entity = "owner"
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"WANDB_MODE": "online"}):
            orig, evaluation = Path(tmp) / "orig", Path(tmp) / "evaluation"
            fit = {"id": "fit", "kind": "sft", "settings": {"tracking_project": "project"}}
            write_json(orig / "plan.json", {"stages": [fit], "tracking": {"enabled": True}})
            write_json(orig / "ledger.json", {"run_id": "train", "stages": [
                {"id": "fit", "path": "02_fit", "status": "succeeded", "attempts": [{"attempt_id": "abc"}]}]})
            write_json(evaluation / "plan.json", {"stages": [{"id": "score", "kind": "evaluate"}],
                                                   "tracking": {"evaluation_training_workspaces": [str(orig)]}})
            write_json(evaluation / "ledger.json", {"run_id": "eval", "stages": [{"id": "score", "status": "succeeded"}]})
            index = {"checkpoints": [
                {"step": 5, "native": {}},
                {"step": 10, "model": {"digest": "first", "manifest": "s3://b/train/fit/checkpoints/abc-r0/000000000010/hf/artifact.json"}},
                {"step": 20, "model": {"digest": "second", "manifest": "s3://b/train/fit/checkpoints/abc-r1/000000000020/hf/artifact.json"}},
            ]}
            scores = {"endpoints": [{"checkpoint_id": ck, "source_id": "math", "decoding_profile": "greedy", "accuracy": .5}
                                    for ck in ("first", "second", "unrelated")]}
            with patch("meftune.orchestration.eval_history.read_output", side_effect=[scores, index]), \
                 patch("meftune.orchestration.eval_history.publish_run") as write:
                result = publish_evaluation(evaluation, "score", entity=entity)
            self.assertEqual(result, {"owner/project/train-fit-abc-r0": [10], "owner/project/train-fit-abc-r1": [20]})
            self.assertEqual(write.call_count, 2)
            self.assertEqual(json.loads((evaluation / "tracking/eval-history-score.json").read_bytes()), result)
