import json
import shutil
import subprocess
import sysconfig
import tempfile
import unittest
from pathlib import Path

from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.orchestration.plan import build_plan

CLI = str(Path(sysconfig.get_path("scripts")) / "meftune")


def plan(name, *overrides, config_dir=None):
    return build_plan(compose_experiment(name, overrides, config_dir))


class PlanTests(unittest.TestCase):
    def test_installed_cli_and_all_five_presets(self):
        jobs = {
            "sft_only": ["curate", "prepare", "fit"],
            "rl_only": ["curate", "policy"],
            "evaluate_only": ["decode", "score"],
            "sft_evaluate": ["curate", "prepare", "fit", "decode_sft", "score_sft"],
            "sft_rl_evaluate": [
                "curate",
                "prepare",
                "fit",
                "decode_sft",
                "score_sft",
                "policy",
                "decode_rl",
                "score_rl",
            ],
        }
        for name, ids in jobs.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                cmd = [CLI, "plan", "--experiment", name]
                result = subprocess.run(cmd, cwd=directory, text=True, capture_output=True, check=True)
                document = json.loads(result.stdout)
                self.assertEqual([s["id"] for s in document["stages"]], ids)
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.assertEqual(document["tracking"]["project"], "meftune2")

    def test_intervening_stages_and_independent_resource_override(self):
        before = plan("sft_rl_evaluate")
        after = plan("sft_rl_evaluate", "_decode_rl.resources.nodes=2")
        stages = {s.id: s for s in after.stages}
        self.assertEqual(stages["decode_rl"].resources["roles"], {"inference": 2})
        self.assertEqual(stages["decode_sft"].resources["roles"], {"inference": 3})
        self.assertEqual(stages["policy"].resources["roles"], {"learner": 1, "rollout": 2})
        self.assertEqual(stages["policy"].dependencies, ["fit", "curate"])
        self.assertEqual(stages["score_rl"].inputs["predictions"], "stage://decode_rl/predictions")
        self.assertEqual(before.stages[:-2], after.stages[:-2])
        self.assertNotEqual(before.fingerprint, after.fingerprint)
        self.assertEqual(
            after.fingerprint, plan("sft_rl_evaluate", "_decode_rl.resources.nodes=2").fingerprint
        )

    def test_objective_swap_and_plain_inputs(self):
        job = plan("sft_only", "meftune@_fit.objective=plain_sft")
        self.assertEqual(job.stages[-1].settings["objective"]["num_views"], 1)
        self.assertEqual(job.stages[-1].settings["sft_config"]["max_length"], 16384)
        self.assertEqual(job.stages[0].outputs["sft/validation"], "sft_data")
        self.assertEqual(job.stages[1].outputs, {"train": "prepared_sft"})

    def test_derived_experiment_can_replace_list_with_inline_stage(self):
        from importlib.resources import files

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "configs"
            shutil.copytree(str(files("meftune.configs")), directory)
            exp = directory / "experiments" / "regrade.yaml"
            exp.write_text("""# @package _global_
defaults: [evaluate_only, _self_]
artifacts:
  saved: {kind: predictions, manifest: 's3://example/predictions/manifest.json', digest: abc}
stages:
  - id: regrade
    kind: evaluate
    inputs: {predictions: 'config://artifacts.saved', tasks: 'config://panel'}
    resources: {queue: cpu, nodes: 1}
""")
            job = plan("regrade", config_dir=directory)
            self.assertEqual([s.id for s in job.stages], ["regrade"])
            self.assertEqual(job.stages[0].dependencies, [])
            self.assertEqual(job.bindings["panel"]["settings"]["harness_task"], "gsm8k")
            self.assertEqual(job.bindings["artifacts.saved"]["kind"], "predictions")
            self.assertNotIn("_decode", job.bindings)

    def test_inference_only_replacement_and_explicit_model_bindings(self):
        from importlib.resources import files

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "configs"
            shutil.copytree(str(files("meftune.configs")), directory)
            (directory / "experiments" / "decode_only.yaml").write_text("""# @package _global_
defaults:
  - evaluate_only
  - /models@models.replica: qwen35_4b_base
  - _self_
_decode: {inputs: {models: ['config://model', 'config://models.replica']}}
stages: ['${_decode}']
""")
            job = plan("decode_only", config_dir=directory)
            self.assertEqual([s.id for s in job.stages], ["decode"])
            self.assertEqual(job.stages[0].inputs["models"], ["config://model", "config://models.replica"])

    def test_curation_token_cap_requires_model_binding(self):
        with self.assertRaisesRegex(ConfigError, "inputs.model"):
            plan("sft_only", "~_curate.inputs.model")
        job = plan("sft_only", "~_curate.inputs.model", "mixtures.sft.max_tokens_per_sample=null")
        self.assertNotIn("model", job.stages[0].inputs)

    def test_model_input_locations_and_secret_redaction(self):
        for location in ("/some/local/export", "s3://example/model"):
            job = plan(
                "evaluate_only",
                f"model.source={location}",
                "model.revision=null",
                "+panel.hf_kwargs.token=testcredential",
            )
            self.assertEqual(job.bindings["model"]["settings"]["source"], location)
            self.assertNotIn("testcredential", repr(job))
            self.assertEqual(job.bindings["panel"]["settings"]["hf_kwargs"]["token"], "<redacted>")

    def test_invalid_plans_name_the_field(self):
        cases = [
            ("sft_only", "_fit.id=prepare", "stages.prepare.id"),
            ("sft_only", "_prepare.inputs.data=stage://fit/final_model", "stages.prepare.inputs.data"),
            ("sft_only", "_fit.inputs.data=stage://curate/sft/train", "stages.fit.inputs.data"),
            ("evaluate_only", "_decode.inputs.tasks=config://missing", "stages.decode.inputs.tasks"),
            ("sft_only", "_fit.kind=other", "kind"),
            ("sft_only", "mixtures.sft.sources.0.weight=-1", "weight"),
            ("sft_only", "mixtures.sft.sources.0.split_ratios=[0.7,0.2]", "split_ratios"),
            ("sft_only", "mixtures.sft.sources.0.member=missing", "member"),
            ("sft_only", "model.supported_stages=[infer]", "model"),
            ("sft_only", "_fit.objective.num_views=1", "tying.weight"),
            ("sft_only", "+_fit.objective.noise.alhpa=42", "alhpa"),
            ("rl_only", "_policy.learner_context_length=32767", "learner_context_length"),
            ("rl_only", "_policy.resources.nodes=2", "resources.roles"),
            ("evaluate_only", "_decode.resources.nodes=zero", "resources.nodes"),
            ("evaluate_only", "_decode.inputs.tasks=[]", "inputs.tasks"),
            ("evaluate_only", "panel._target_=meftune.models.qwen35.Qwen35Model", "_target_"),
            ("sft_only", "_fit.outputs=[unexpected]", "outputs"),
        ]
        for job, override, path in cases:
            with self.subTest(override=override), self.assertRaises(ConfigError) as caught:
                plan(job, override)
            self.assertIn(path, str(caught.exception))

    def test_cli_failure_is_nonzero_without_traceback(self):
        p = subprocess.run(
            [CLI, "plan", "--experiment", "sft_only", "--", "_fit.id=prepare"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("stages.prepare.id", p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        self.assertFalse(p.stdout)


if __name__ == "__main__":
    unittest.main()
