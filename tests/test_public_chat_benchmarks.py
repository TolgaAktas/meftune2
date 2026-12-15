"""Regression checks for final-checkpoint public scoring and full-test denominators."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from meftune.artifacts.store import write_json
from research.nemotron_4b import public_benchmarks as public


class PublicChatTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.panel = root / "panel"
        self.pred = root / "pred"
        self.panel.mkdir()
        self.pred.mkdir()
        config = Path(public.__file__).resolve().parents[2] / "configs/datasets"
        sources = {name: yaml.safe_load((config / f"{name}.yaml").read_text()) for name in public.COUNTS}
        write_json(self.panel / "sources.json", sources)
        counts = patch.dict(public.COUNTS, {"gsm8k": 2, "math500": 2}, clear=True)
        counts.start()
        self.addCleanup(counts.stop)
        answers = [
            ("gsm8k", "a", "#### 3", "#### 200</think>#### 3"),
            ("gsm8k", "b", "#### 5", "Working through it. #### 5"),
            ("math500", "c", "4", r"\boxed{1}</think>\boxed{2+2}"),
            ("math500", "d", "7", r"\boxed{7}</think>\boxed{5}"),
        ]
        examples = []
        self.rows = []
        for source, sample, answer, text in answers:
            verifier = {"document": {"question": "What is the answer?", "answer": answer}} if source == "gsm8k" else {"expected_answer": answer}
            examples.append(dict(source_id=source, sample_id=sample, problem_id=sample, verifier_json=json.dumps(verifier)))
            self.rows.append(dict(source_id=source, sample_id=sample, problem_id=sample, checkpoint_id="ck",
                                  decoding_profile="greedy", draw_id="0", completion=text,
                                  finish_reason="length" if sample == "b" else "stop"))
        pq.write_table(pa.Table.from_pylist(examples), self.panel / "test.parquet")
        write_json(self.pred / "manifest.json", {"models": ["ck"], "prompt_digest": public.PROMPTS,
                                                 "draws": [["greedy", "0"]], "rows": 4, "shards": ["rank0"]})

    def score(self, rows):
        (self.pred / "rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return public.score_predictions(self.panel, self.pred, "ck")

    def test_final_section_and_denominators(self):
        (gsm, math), scores = self.score(self.rows)
        self.assertEqual((gsm["draws"], gsm["correct"], gsm["flexible_numeric_correct"], gsm["no_final_section"]), (2, 1, 1, 1))
        self.assertEqual((math["draws"], math["correct"], math["accuracy"]), (2, 1, 0.5))
        self.assertEqual([r["correct"] for r in scores], [1, 0, 1, 0])

    def test_mixed_checkpoint_duplicate_or_missing_prediction(self):
        for rows, error in [([dict(self.rows[0], checkpoint_id="other")], "registered example"),
                            ([self.rows[0], self.rows[0]], "Duplicate"), (self.rows[:-1], "Missing")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.score(rows)
