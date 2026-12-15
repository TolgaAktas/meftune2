import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from meftune.artifacts.store import digest, encoded, write_json
from research.nemotron_4b import final_judge_panel as panel


class FinalJudgePanelTests(unittest.TestCase):
    def test_only_final_checkpoint_answers_reach_the_judge(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = "b" * 64
            source = {"sample_id": "one", "problem_id": "p", "question": "One plus one?", "reference": "2",
                      "16k": {"completion": "work</think>2", "finish_reason": "stop", "grade": "correct"}}
            original = root / "base.jsonl"
            original.write_bytes(encoded(source) + b"\n")
            config = root / "base.yaml"
            write_json(config, {"predictions": str(original), "predictions_sha256": digest(original.read_bytes()),
                       "prompt_digest": "panel", "tracking": {"run": "entity/project/base"}})
            stages = [{"id": key, "manifest": {"kind": "stage", "manifest": key, "digest": key},
                       "attempts": [{"attempt_id": "att"}], "path": key} for key in ("fit", "decode", "score")]
            write_json(root / "ledger.json", {"run_id": "job", "status": "succeeded", "plan_fingerprint": "id", "stages": stages})
            write_json(root / "plan.json", {"fingerprint": "id", "stages": [
                {"id": "fit", "settings": {"tracking_project": "project"}},
                {"id": "decode", "settings": {"max_new_tokens": 16384}}]})
            final = {"kind": "model", "digest": checkpoint,
                     "manifest": "s3://bucket/job/fit/checkpoints/att-r0/000000000224/hf/artifact.json"}
            def load(ref):
                outputs = {"fit": {"final_model": final}, "decode": {"predictions": {
                    "kind": "predictions", "digest": "pred", "manifest": "pred"}}, "score": {"scores": {
                    "kind": "scores", "digest": "score", "manifest": "scores"}}}
                return None, {"outputs": outputs[ref.manifest]}

            def materialize(ref, folder):
                folder.mkdir()
                rows = []
                for ck, value in [("earlier", "EARLY RESPONSE"), (checkpoint, "work</think>two")]:
                    row = {"sample_id": "one", "problem_id": "p", "source_id": "nemotron",
                           "decoding_profile": "greedy", "draw_id": "0", "checkpoint_id": ck}
                    if ref.kind == "predictions":
                        row.update(completion=value, finish_reason="stop")
                    else:
                        row.update(status="scored", metrics={"accuracy": 1})
                    rows.append(row)
                if ref.kind == "predictions":
                    write_json(folder / "manifest.json", {"prompt_digest": "panel", "shards": {"first": {}}})
                name = "first.jsonl" if ref.kind == "predictions" else "items.jsonl"
                (folder / name).write_bytes(b"".join(encoded(r) + b"\n" for r in rows))

            index = {"checkpoints": [{"model": {"digest": "earlier"}, "step": 100}, {"model": final, "step": 224}]}
            scores = {"endpoints": [{"draws": 1, "correct": 1, "source_id": "nemotron",
                                      "checkpoint_id": checkpoint, "decoding_profile": "greedy"}]}
            with patch.object(panel, "load_ref", side_effect=load), patch.object(panel, "materialize", side_effect=materialize), \
                 patch.object(panel, "read_output", side_effect=[index, scores]):
                target = panel.prepare(root, root / "output", config)
            self.assertEqual(target, "entity/project/job-fit-att-r0")
            new = json.loads((root / "output/judge.json").read_bytes())
            self.assertEqual(new["tracking"]["checkpoint"], checkpoint)
            self.assertEqual(new["tracking"]["step"], 224)
            self.assertEqual(panel.load_panel(new, "16k", None)["one"]["predicted_answer"], "two")
