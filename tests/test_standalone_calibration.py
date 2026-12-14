import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from meftune.artifacts.store import digest, encoded
from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.studies.optimize import apply_recipe, candidates, configure, run_study
from research.nemotron_4b.calibrate import cells, direct_space


class StandaloneCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = compose_experiment("sft_only")
        self.fit = self.cfg.stages[-1]
        self.grid = dict(training_samples=50000, max_tokens_per_sample=16384, registered_rosters={},
                         neftune_alphas=[5], noise_schemes=["neftune"], ties=["jsd","centered_logit_l2"],
                         strengths=[{"alpha":5,"gradient_ratio":v} for v in (0.01, 0.1, 1.0)])
        self.records = [dict(scheme=s, loss=l, alpha=a, weight=w)
                        for (s,l,a),w in zip(cells(self.grid), [400, 1.5], strict=True)]
        self.model = {"source": self.cfg.model.source, "revision": self.cfg.model.revision}

    def test_each_gradient_measurement_supplies_all_ratios(self):
        space = direct_space(self.grid, self.model, {"data_digest":"tune"}, self.records)
        arms = candidates(space)
        self.assertEqual([a["weight"] for a in arms[2:]], [4,40,400,0.015,0.15000000000000002,1.5])
        for i, arm in enumerate(arms):
            self.fit.gradient_ratio = 9
            configure(self.fit, arm)
            self.assertIsNone(self.fit.gradient_ratio)
            self.assertEqual(self.fit.objective.num_views, 1 if i < 2 else 2)
            self.assertEqual(self.fit.objective.tying.weight, arm.get("weight",0))
        with TemporaryDirectory() as tmp:
            doc = encoded({"candidate": arms[-1], "weight": 88})
            path = Path(tmp)/(digest(doc)+".json")
            path.write_bytes(doc)
            self.fit.recipe_ref = str(path)
            with self.assertRaisesRegex(ValueError, "differs"):
                apply_recipe(self.fit)

    def test_incomplete_duplicate_or_nonfinite_measurements_rejected(self):
        for records in (self.records[:-1], [*self.records,self.records[0]], [{**self.records[0],"weight":float("nan")},self.records[1]]):
            with self.assertRaises(ValueError):
                direct_space(self.grid,self.model,{"data_digest":"tune"},records)

    def test_study_rejects_unmeasured_design_and_wrong_model(self):
        with self.assertRaisesRegex(ConfigError, "standalone calibration"):
            run_study(self.cfg,self.grid,None)
        space = direct_space(self.grid, {**self.model,"revision":"different"}, {"data_digest":"tune"}, self.records)
        with self.assertRaisesRegex(ConfigError, "model or tuning data"):
            run_study(self.cfg,space,None)
