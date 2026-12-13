import unittest
from importlib.util import find_spec

from meftune.configuration.compose import compose_experiment
from meftune.data_mixture.base import evaluate_mixed
from meftune.data_mixture.gsm8k import GSM8K
from meftune.data_mixture.math500 import Math500
from meftune.data_mixture.math_grading import MathConfig
from meftune.data_mixture.nemotron_rl_math_v2 import NemotronRLMath
from meftune.data_mixture.nemotron_sft_math_v4 import NemotronSFTMath
from meftune.data_mixture.schema import EvaluationRecord


@unittest.skipUnless(find_spec("math_verify") and find_spec("lm_eval"), "install meftune[grading]")
class GradingTests(unittest.TestCase):
    def test_symbolic_protocol_applies_to_all_math_sources(self):
        rows = [
            (r"\frac{1}{2}", r"First I considered 6. Final answer: \boxed{2/4}.", "scored", 1.0),
            ("42", r"<think>42</think>\boxed{41}", "scored", 0.0),
            ("42", r"intermediate \boxed{42}. Final answer is unknown", "unparseable_prediction", 0.0),
            ("42", r"$42$ somewhere. No final value.", "unparseable_prediction", 0.0),
            ("$no valid answer$", "anything", "invalid_reference", None),
            (None, "0", "invalid_reference", None),
        ]
        for cls in (NemotronRLMath, NemotronSFTMath, Math500):
            grader = cls(MathConfig(), None)
            for gold, output, status, acc in rows:
                with self.subTest(adapter=cls.__name__, gold=gold, output=output):
                    (result,) = grader.evaluate(
                        [EvaluationRecord("id", "0", output, {"expected_answer": gold})]
                    )
                    self.assertEqual((result.status, result.metrics.get("accuracy")), (status, acc))
        data = Math500(MathConfig(dataset_path="math", hf_split="test"), None)
        record = data.normalize({"problem": "Q?", "answer": "5", "solution": "secret", "unique_id": "2020/2"})
        self.assertEqual(record.source.uuid, "2020/2")
        self.assertEqual(data.render_inputs(record, training=False), [{"role": "user", "content": "Q?"}])

    def test_mixed_dispatch_and_official_gsm8k_filters(self):
        gsm = GSM8K(compose_experiment("evaluate_only").panel, None)
        doc = {"question": "How many?", "answer": "reason #### 1,234"}
        row = gsm.normalize(doc)
        self.assertEqual(gsm.render_inputs(row, training=False), "Question: How many?\nAnswer:")
        records = [
            EvaluationRecord("same", "0", "1234", row.verifier, "gsm"),
            EvaluationRecord("same", "0", "42", {"expected_answer": "42"}, "math"),
            EvaluationRecord("same", "1", "#### 1,234", row.verifier, "gsm"),
            EvaluationRecord("same", "1", "0", {"expected_answer": ""}, "math"),
        ]
        adapters = {"gsm": gsm, "math": Math500(MathConfig(), None)}
        scored = evaluate_mixed(adapters, records)
        self.assertEqual([r.source_id for r in scored], ["gsm", "math", "gsm", "math"])
        self.assertEqual([r.metrics.get("accuracy") for r in scored], [0.0, 1.0, 1.0, None])
        self.assertEqual(scored[0].metrics["exact_match/flexible-extract"], 1.0)
        self.assertEqual(scored[0].status, "unparseable_prediction")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_mixed(adapters, records + records[:1])
