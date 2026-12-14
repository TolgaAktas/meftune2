import unittest

from meftune.training.sft.convergence import summarize


class ConvergenceTests(unittest.TestCase):
    def test_sustained_budget_requires_later_confirmation(self):
        rows = [{"step": i, "panel_nll": v} for i, v in enumerate([1.2, 1.001, 1.04, 1.003, 1.0, 1.002])]
        self.assertEqual(summarize(rows, 0.01)["earliest_sustained"]["step"], 3)
        self.assertIsNone(summarize(rows[:5], 0.01)["earliest_sustained"])
