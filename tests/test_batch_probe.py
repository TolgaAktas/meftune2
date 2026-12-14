import unittest

from research.nemotron_4b.batch_probe import select_batch


class BatchProbeTests(unittest.TestCase):
    def test_real_sequence_peaks_and_ooms_exclude_faster_candidates(self):
        baseline = dict(fits=True, useful_tokens=100, useful_tokens_s=5, fraction=0.20)
        faster = dict(baseline, useful_tokens_s=8, fraction=0.85)
        trials = [baseline, dict(baseline, useful_tokens_s=10, fraction=0.99),
                  dict(fits=False, reason="cuda_oom"), faster]
        self.assertEqual(select_batch(trials, 0.95), (faster, 1.6))
        with self.assertRaisesRegex(ValueError, "token exposure"):
            select_batch([baseline, dict(faster, useful_tokens=90)], 0.95)
        with self.assertRaisesRegex(ValueError, "memory margin"):
            select_batch(trials, 0.1)
