import unittest

from research.nemotron_4b.batch_probe import plain_probe_settings, select_batch


class BatchProbeTests(unittest.TestCase):
    def test_plain_probe_uses_frozen_objective_and_rejects_calibration(self):
        from dataclasses import asdict
        from meftune.configuration.compose import compose_experiment
        from meftune.orchestration.plan import build_plan

        overrides = [f"artifacts.{key}.{field}={value}" for key in ("tune", "dev")
                     for field, value in (("digest", "a" * 64), ("manifest", "/test/artifact.json"))]
        plan = asdict(build_plan(compose_experiment("registered_plain_sft", overrides)))
        stage, spec = plain_probe_settings(plan)
        self.assertEqual((stage.objective.num_views, spec["max_length"], spec["attention"]),
                         (1, 16384, "flash_attention_4"))
        stage_spec = next(s for s in plan["stages"] if s["kind"] == "sft")
        stage_spec["settings"]["gradient_ratio"] = 0.1
        with self.assertRaisesRegex(ValueError, "calibration"):
            plain_probe_settings(plan)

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
