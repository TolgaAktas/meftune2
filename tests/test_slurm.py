import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meftune.artifacts.store import write_json
from meftune.configuration.compose import compose_experiment
from meftune.infrastructure.slurm import observe_slurm, scripts
from meftune.orchestration.plan import build_plan


class SlurmTests(unittest.TestCase):
    def test_allocation_shape_and_reattach(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            attempt = root / "attempt"
            attempt.mkdir()
            release = {
                "containers": {
                    k: "registry/" + k + "@sha256:" + "0" * 64 for k in ["cpu", "gpu"]
                }
            }
            write_json(root / "release.json", release)
            deploy = {
                "image_release": str(root / "release.json"),
                "gpus_per_node": 8,
                "shared_root": str(root),
                "poll_seconds": 0.01,
            }
            cfg = compose_experiment("sft_rl_evaluate")
            plan = build_plan(cfg)
            for stage in plan.stages:
                spec = {"kind": stage.kind, "resources": stage.resources}
                write_json(
                    attempt / "request.json",
                    {"working_directory": str(root), "stage": spec},
                )
                if stage.kind == "rl":
                    continue  # C19 owns the heterogeneous verl launcher.
                _, cmd = scripts(attempt, spec, deploy, release)
                self.assertEqual(
                    cmd[cmd.index("--nodes") + 1], str(stage.resources["nodes"])
                )
                if stage.kind in ["sft", "infer"]:
                    self.assertIn(
                        "--nproc-per-node=8", (attempt / "host.sh").read_text()
                    )
                for f in ["batch.sh", "host.sh"]:
                    subprocess.run(["bash", "-n", str(attempt / f)], check=True)
            calls = []

            def invoke(cmd):
                calls.append(cmd)
                return (
                    "42" if cmd[0] == "sbatch" else "JobHeldUser" if "%r" in cmd else ""
                )

            with patch("meftune.infrastructure.slurm.command", side_effect=invoke):
                first = observe_slurm(attempt, deploy)
                self.assertEqual(next(first), ("running", {"slurm_job_id": "42"}))
                first.close()
                write_json(attempt / "result.json", {"ok": True})
                self.assertEqual(
                    list(observe_slurm(attempt, deploy))[-1],
                    ("publishing", {"ok": True}),
                )
                self.assertEqual(sum(c[0] == "sbatch" for c in calls), 1)

    def test_image_plan_and_cluster_config(self):
        import os

        from omegaconf import OmegaConf

        from meftune.infrastructure.images import image_build

        root = Path(__file__).resolve().parents[1]
        settings = {
            name: "fixture"
            for name in [
                "MEFTUNE_IMAGE_BUCKET",
                "MEFTUNE_GPU_AMI",
                "MEFTUNE_CPU_AMI",
                "MEFTUNE_SUBNET",
                "MEFTUNE_KEY_PAIR",
                "MEFTUNE_SPOT_READER_ARN",
                "MEFTUNE_ARTIFACT_BUCKET",
                "MEFTUNE_FSX_ID",
                "AWS_REGION",
            ]
        }
        with patch.dict(
            os.environ, {**settings, "MEFTUNE_PARENT_AMI": "ami-00000000000000001"}
        ):
            spec = root / "infra/aws/images/release.yaml"
            with patch(
                "boto3.Session", side_effect=AssertionError("preview contacted AWS")
            ):
                plan = image_build(spec, Path("unused"), preview=True)
                self.assertEqual(plan, image_build(spec, Path("unused"), preview=True))
            cluster = OmegaConf.to_container(
                OmegaConf.load(root / "infra/aws/cluster.yaml"), resolve=True
            )
            self.assertEqual(
                cluster["Scheduling"]["SlurmQueues"][1]["ComputeResources"][0][
                    "MaxCount"
                ],
                3,
            )
