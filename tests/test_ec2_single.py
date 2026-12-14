import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

from infra.aws.ec2.allocate import allocate, target
from meftune.artifacts.store import write_json
from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.infrastructure import ec2_single, local
from meftune.orchestration.controller import worker_request
from meftune.orchestration.ledger import initialize, status
from meftune.orchestration.plan import build_plan


class EC2Tests(unittest.TestCase):
    def test_profiles_and_post_fit_decoding(self):
        for profile, instance, attention in [
            ("ec2_b300", "p6-b300.48xlarge", "flash_attention_4"),
            ("ec2_p5en", "p5en.48xlarge", "flash_attention_3"),
        ]:
            cfg = compose_experiment("sft_evaluate", [f"deployment={profile}"])
            plan = build_plan(cfg)
            self.assertEqual(plan.deployment["ec2"]["instance_type"], instance)
            self.assertEqual([s.resources["nodes"] for s in plan.stages], [1] * 5)
            fit, decode, score = plan.stages[-3:]
            self.assertEqual(fit.settings["attention_backend"], attention)
            self.assertEqual(decode.settings["attention_backend"], attention)
            self.assertEqual(decode.settings["dtype"], "bfloat16")
            zero = fit.settings["sft_config"]["deepspeed"]["zero_optimization"]
            self.assertEqual(zero["stage"], 2)
            self.assertTrue(zero["overlap_comm"] and zero["reduce_scatter"])
            self.assertEqual(
                fit.settings["sft_config"]["gradient_accumulation_steps"], 3
            )
            self.assertIn(fit.id, decode.dependencies)
            self.assertIn(decode.id, score.dependencies)
            cfg.stages[2].sft_config["per_device_train_batch_size"] = 4
            with self.assertRaisesRegex(ConfigError, "divisible"):
                build_plan(cfg)
        with self.assertRaisesRegex(ConfigError, "verl"):
            build_plan(compose_experiment("rl_only", ["deployment=ec2_b300"]))

    def test_ec2_requires_deepspeed_and_checks_running_engine(self):
        from types import SimpleNamespace
        from meftune.stages.sft import distributed_receipt

        cfg = compose_experiment("sft_only", ["deployment=ec2_b300"])
        fit = cfg.stages[-1]
        plan = build_plan(cfg)
        engine = Mock(dp_world_size=8)
        engine.zero_optimization_stage.return_value = 2
        engine.train_micro_batch_size_per_gpu.return_value = 1
        engine.gradient_accumulation_steps.return_value = 3
        engine.train_batch_size.return_value = 24
        trainer = Mock(deepspeed=engine)
        trainer.args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=3)
        trainer.args.hf_deepspeed_config = Mock()
        trainer.args.hf_deepspeed_config.get_value.return_value = 2
        settings = SimpleNamespace(**plan.stages[-1].settings)
        trainer.model.config.get_text_config.return_value._attn_implementation = settings.attention_backend
        self.assertEqual(distributed_receipt(trainer, plan.deployment, settings)["global_batch"], 24)
        engine.dp_world_size = 1
        with self.assertRaisesRegex(RuntimeError, "observed"):
            distributed_receipt(trainer, plan.deployment, settings)
        del fit.sft_config["deepspeed"]
        with self.assertRaisesRegex(ConfigError, "DeepSpeed"):
            build_plan(cfg)

    def test_worker_cannot_start_a_study(self):
        from meftune.studies.optimize import run_study

        with (
            patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "8"}),
            self.assertRaisesRegex(local.RunError, "outside torchrun"),
        ):
            run_study(None, {}, None)

    def test_occurrence_noise_replays_after_worker_reassignment(self):
        from types import SimpleNamespace

        import torch

        from meftune.objectives.noise import perturb
        from meftune.training.sft.trainer import ObjectiveSFTTrainer

        trainer = SimpleNamespace(
            state=SimpleNamespace(epoch=0, global_step=0),
            accelerator=SimpleNamespace(process_index=0, num_processes=8),
            objective=SimpleNamespace(tying=SimpleNamespace(weight=0)),
        )
        inputs = {"sample_ids": ["same"], "lengths": [3], "meftune_ordinals": [104]}
        draws = []

        def model(meftune_batch):
            draws.append(
                perturb(
                    torch.zeros(1, 3, 4),
                    torch.ones(1, 3, dtype=torch.bool),
                    meftune_batch["documents"],
                    SimpleNamespace(scheme="neftune", alpha=5),
                    seed=17,
                    view=0,
                )
            )
            return torch.ones(4)

        for rank, micro, epoch in [(0, 0, 0), (7, 2, 0), (0, 0, 1)]:
            trainer.accelerator.process_index = rank
            trainer.state.epoch = epoch
            inputs["microbatch_index"] = micro
            ObjectiveSFTTrainer.compute_loss(
                trainer, model, inputs, num_items_in_batch=torch.tensor([3, 3])
            )
        self.assertTrue(torch.equal(draws[0], draws[1]))
        self.assertFalse(torch.equal(draws[0], draws[2]))

    def test_hardware_mismatch_fails_before_training(self):
        deploy = build_plan(
            compose_experiment("sft_only", ["deployment=ec2_b300"])
        ).deployment
        runtime = "sha256:" + "0" * 64
        deploy["image_release"] = runtime
        with (
            patch.dict(os.environ, {"MEFTUNE_RUNTIME_ID": runtime}),
            patch.object(ec2_single, "metadata", return_value="p5en.48xlarge"),
            self.assertRaisesRegex(local.RunError, "observed"),
        ):
            ec2_single.check_runtime(deploy, True)

    def test_cpu_stage_uses_real_worker_and_result_handoff(self):
        with TemporaryDirectory() as tmp:
            cfg = compose_experiment(
                "local_handoff",
                [
                    "deployment=ec2_b300",
                    f"run_root={tmp}",
                    f"deployment.shared_root={tmp}",
                    "deployment.image_release=sha256:" + "a" * 64,
                ],
            )
            plan = build_plan(cfg)
            run = initialize(plan, cfg, "smoke")
            from dataclasses import asdict

            attempt = run / "00_produce/attempts/a"
            attempt.mkdir(parents=True)
            request = worker_request(
                asdict(plan), status(run), asdict(plan.stages[0]), "a"
            )
            write_json(attempt / "request.json", request)
            with (
                patch.object(ec2_single, "boot_id", return_value="boot"),
                patch.object(
                    ec2_single,
                    "check_runtime",
                    return_value={"stubbed_gpu_inventory": True},
                ),
                (attempt / "worker.lock").open("ab") as claim,
            ):
                ec2_single.supervise(attempt, claim.fileno())
            result = json.loads((attempt / "result.json").read_bytes())
            self.assertEqual(
                (
                    attempt / result["outputs"]["text"]["directory"] / "message.txt"
                ).read_text(),
                "MEFTune local handoff",
            )

    def test_eight_torchrun_ranks_and_single_supervisor_commit(self):
        # Exercise the real elastic launcher without importing CUDA or claiming hardware parity.
        with TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempt"
            attempt.mkdir()
            write_json(
                attempt / "request.json",
                {
                    "stage": {"kind": "infer"},
                    "ec2_deployment": {"gpus_per_node": 8, "shared_root": tmp},
                },
            )
            command = ec2_single.stage_command(attempt, "infer", 8)
            self.assertIn("--standalone", command)
            self.assertEqual(
                command[-3:],
                ["meftune.infrastructure.worker", str(attempt), "--distributed"],
            )
            fixture = Path(tmp) / "rank_probe.py"
            fixture.write_text(
                "import os, sys\nfrom pathlib import Path\n"
                "root=Path(sys.argv[1])/'allocations/0'\n"
                "(root/os.environ['RANK']).write_text(os.environ['WORLD_SIZE'])\n"
                "if os.environ['RANK']=='0': (root/'worker-result.json').write_text('{}')\n"
            )
            command[command.index("--module") :] = [str(fixture), str(attempt)]
            with (
                patch.object(ec2_single, "boot_id", return_value="boot"),
                patch.object(ec2_single, "check_runtime", return_value={}),
                patch.object(ec2_single, "stage_command", return_value=command),
                (attempt / "worker.lock").open("ab") as claim,
            ):
                ec2_single.supervise(attempt, claim.fileno())
            self.assertEqual(
                [(attempt / f"allocations/0/{r}").read_text() for r in range(8)],
                ["8"] * 8,
            )
            self.assertEqual(json.loads((attempt / "result.json").read_bytes()), {})

    def test_failed_agent_cannot_commit_early_rank_zero_result(self):
        with TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            write_json(
                attempt / "request.json",
                {
                    "stage": {"kind": "infer"},
                    "ec2_deployment": {"shared_root": tmp, "gpus_per_node": 8},
                },
            )
            write_json(
                attempt / "allocations/0/worker-result.json", {"premature": True}
            )
            with (
                patch.object(ec2_single, "boot_id", return_value="boot"),
                patch.object(ec2_single, "check_runtime", return_value={}),
                patch.object(
                    ec2_single,
                    "stage_command",
                    return_value=[sys.executable, "-c", "exit(3)"],
                ),
                (attempt / "worker.lock").open("ab") as claim,
                self.assertRaisesRegex(local.RunError, "status 3"),
            ):
                ec2_single.supervise(attempt, claim.fileno())
            self.assertFalse((attempt / "result.json").exists())

    def test_same_boot_reattachment_and_new_boot_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "started.json", {"generation": 0, "boot_id": "A", "pid": 7}
            )
            write_json(
                root / "request.json", {"ec2_deployment": {"node_failure_retries": 1}}
            )
            with patch.object(local, "boot_id", return_value="A"):
                self.assertEqual(local._poll_or_launch(root, ec2=True)[0], "failed")
            with (
                patch.object(local, "boot_id", return_value="B"),
                patch.object(local.subprocess, "Popen") as child,
            ):
                self.assertEqual(local._poll_or_launch(root, ec2=True)[0], "running")
                self.assertEqual(
                    child.call_args.args[0][2], "meftune.infrastructure.ec2_single"
                )

    def test_capacity_fallback_and_ambiguous_submission(self):
        options = [target("ec2_b300", "lt-123a:2"), target("ec2_p5en", "lt-456b:1")]
        rejected = ClientError(
            {"Error": {"Code": "InsufficientInstanceCapacity"}}, "RunInstances"
        )
        client = Mock()
        client.run_instances.side_effect = [
            rejected,
            TimeoutError(),
            {"Instances": [{"InstanceId": "i-1"}]},
        ]
        with TemporaryDirectory() as tmp:
            state = Path(tmp) / "allocation.json"
            with self.assertRaises(TimeoutError):
                allocate(client, state, "site", options)
            self.assertEqual(
                allocate(client, state, "site", options)["profile"], "ec2_p5en"
            )
            self.assertEqual(
                allocate(client, state, "site", options)["instance_id"], "i-1"
            )
            calls = [call.kwargs for call in client.run_instances.call_args_list]
            self.assertEqual(
                [r["InstanceType"] for r in calls],
                ["p6-b300.48xlarge", "p5en.48xlarge", "p5en.48xlarge"],
            )
            self.assertEqual(calls[1]["ClientToken"], calls[2]["ClientToken"])
            self.assertTrue(all(r["MaxCount"] == 1 for r in calls))
