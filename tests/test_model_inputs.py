import tempfile
import unittest
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from meftune.artifacts.manifest import ArtifactRef, capture_outputs
from meftune.artifacts.models import NATIVE, resolve_model
from meftune.artifacts.publisher import StagePublisher
from meftune.artifacts.store import (
    ArtifactError,
    LocalStore,
    S3Store,
    digest,
    write_json,
)
from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.configuration.schema import NativeRequirement
from meftune.infrastructure.worker import execute
from meftune.models.qwen35 import Qwen35Model
from meftune.orchestration.contracts import StageResult
from meftune.orchestration.controller import worker_request
from meftune.orchestration.plan import build_plan


class ModelInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.cache = self.work / "cache"
        self.path = self.work / "snapshot"
        self.path.mkdir()
        write_json(self.path / "config.json", {"model_type": "qwen3_5"})
        write_json(self.path / "tokenizer_config.json", {"tokenizer_class": "TokenizersBackend"})
        write_json(
            self.path / "tokenizer.json",
            {"model": {"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"}},
        )
        for name in ("one.safetensors", "two.safetensors"):
            (self.path / name).write_bytes(name.encode())
        write_json(
            self.path / "model.safetensors.index.json",
            {"weight_map": {"x": "one.safetensors", "y": "two.safetensors"}},
        )
        self.cfg = replace(compose_experiment("sft_only").model, source=str(self.path), revision=None)

    def resolve(self, **kwargs):
        return resolve_model(self.cfg, self.cache, **kwargs)

    def test_local_snapshot_and_weights_only_branch(self):
        self.cfg.intent = "branch"
        old = self.resolve()
        self.assertEqual((old.intent, old.capability), ("branch", "portable_model"))
        self.assertEqual(self.resolve(), old)
        (self.path / "one.safetensors").write_bytes(b"new")
        self.assertNotEqual(self.resolve().digest, old.digest)
        self.assertEqual((old.path / "one.safetensors").read_bytes(), b"one.safetensors")
        (self.path / "one.safetensors").unlink()
        with self.assertRaisesRegex(ArtifactError, "weight shard"):
            self.resolve()
        tokenizer = self.resolve(tokenizer_only=True)
        self.assertEqual(tokenizer.capability, "tokenizer")
        self.assertFalse(list(tokenizer.path.glob("*.safetensors")))
        (tokenizer.path / "config.json").write_bytes(b"changed")
        with self.assertRaises(ArtifactError):
            self.resolve(tokenizer_only=True)

    def test_exact_resume_validation_and_native_branch(self):
        with self.assertRaisesRegex(ConfigError, "native"):
            compose_experiment("sft_only", ["model.intent=resume"])
        req = NativeRequirement("sft", "original", "fit", "a" * 64)
        self.cfg = replace(self.cfg, intent="resume", native=req)
        with self.assertRaisesRegex(ArtifactError, "Weights-only"):
            self.resolve()
        components = {}
        checksums = {}
        for role in ("model", "optimizer", "scheduler", "rng", "cursor", "trainer"):
            components[role] = [f"native/{role}"]
            part = self.path / components[role][0]
            part.parent.mkdir(exist_ok=True)
            part.write_bytes(role.encode())
            checksums[components[role][0]] = digest(part.read_bytes())
        write_json(
            self.path / NATIVE,
            {
                "schema_version": 1,
                "stage_kind": "sft",
                "run_id": "original",
                "stage_id": "fit",
                "compatibility_digest": "a" * 64,
                "step": 21,
                "components": components,
                "sha256": checksums,
            },
        )
        resolved = self.resolve()
        self.assertEqual(resolved.capability, "sft_resume")
        self.assertEqual(resolved.checkpoint["step"], 21)
        self.cfg.intent = "branch"
        self.assertEqual(self.resolve().intent, "branch")
        for changed in (
            replace(req, stage_kind="rl"),
            replace(req, run_id="other"),
            replace(req, compatibility_digest="b" * 64),
        ):
            with self.subTest(changed=changed), self.assertRaisesRegex(ArtifactError, "mismatch"):
                resolve_model(replace(self.cfg, native=changed), self.cache)
        rl_parent = replace(req, stage_kind="rl")
        rl_doc = {**resolved.checkpoint, "stage_kind": "rl"}
        write_json(self.path / NATIVE, rl_doc)
        self.cfg = replace(self.cfg, native=rl_parent, intent="resume")
        with self.assertRaisesRegex(ArtifactError, "Incomplete native"):
            self.resolve()
        (self.path / "native/rollout").write_bytes(b"rollout")
        rl_doc["components"]["rollout"] = ["native/rollout"]
        rl_doc["sha256"]["native/rollout"] = digest(b"rollout")
        write_json(self.path / NATIVE, rl_doc)
        self.assertEqual(self.resolve().capability, "rl_resume")
        (self.path / "native/optimizer").write_bytes(b"different")
        with self.assertRaisesRegex(ArtifactError, "checksum"):
            self.resolve()
        (self.path / "native/optimizer").unlink()
        with self.assertRaisesRegex(ArtifactError, "Missing native"):
            self.resolve()

    def publish(self, store):
        pub = StagePublisher(store, "run/fit")
        pub.begin("one")
        expected = {"final_model": "model"}
        inventory = capture_outputs(self.work, expected, StageResult({"final_model": "snapshot"}, {}))
        stage = pub.publish({"fence": "one"}, self.work, expected, inventory)
        from meftune.artifacts.manifest import load_ref

        return ArtifactRef(**load_ref(stage)[1]["outputs"]["final_model"])

    def test_stage_artifact_and_local_manifest(self):
        ref = self.publish(LocalStore(self.work / "store"))
        self.cfg = replace(self.cfg, source=ref.manifest, manifest_digest=ref.digest)
        self.assertEqual(self.resolve().digest, ref.digest)
        self.assertEqual(self.resolve(artifact=ref), self.resolve())
        self.cfg.manifest_digest = "0" * 64
        with self.assertRaises(ArtifactError):
            self.resolve()

    def test_preparation_worker_reads_only_tokenizer_from_stage_artifact(self):
        ref = self.publish(LocalStore(self.work / "store"))
        (Path(ref.manifest).parent / "files/one.safetensors").unlink()
        plan = asdict(build_plan(compose_experiment("sft_only")))
        spec = plan["stages"][1]
        attempt = self.work / "attempt"
        write_json(
            attempt / "request.json",
            {
                "producer": {"run_id": "run", "fence": "attempt"},
                "stage": spec,
                "bindings": {},
                "artifacts": {"model": [asdict(ref)]},
                "model_cache": str(self.cache),
            },
        )

        def prepared(context, inputs):
            (local,) = inputs.artifacts["model"]
            self.assertEqual(local.digest, ref.digest)
            files = Path(local.local_path)
            self.assertTrue((files / "tokenizer.json").is_file())
            self.assertFalse((files / "two.safetensors").exists())
            write_json(Path(context.workspace) / "prepared/summary.json", {"rows": 1})
            return StageResult({"train": "prepared"}, {})

        with patch(
            "meftune.infrastructure.worker.get_class", return_value=lambda: SimpleNamespace(run=prepared)
        ):
            execute(attempt)
        self.assertTrue((attempt / "result.json").exists())

    def test_worker_resolution_uses_submission_directory_and_native_owner(self):
        plan = asdict(build_plan(compose_experiment("sft_only", ["model.source=./snapshot"])))
        ledger = {
            "submission_directory": str(self.work),
            "stages": [],
            "run_id": "run",
            "code_fingerprint": "code",
            "plan_fingerprint": plan["fingerprint"],
        }
        request = worker_request(plan, ledger, plan["stages"][0], "attempt")
        self.assertEqual(request["bindings"]["model"][0]["settings"]["source"], str(self.path))
        cfg = replace(self.cfg, intent="resume", native=NativeRequirement("sft", "parent", "fit", "a" * 64))
        adapter = Qwen35Model(cfg, SimpleNamespace(run_id="other", stage_id="fit"))
        with self.assertRaisesRegex(ArtifactError, "original run and stage"):
            adapter.resolve(self.cache)

    @unittest.skipUnless(find_spec("moto"), "install meftune[test]")
    def test_s3_manifest_and_tokenizer_only_materialization(self):
        import boto3
        from moto import mock_aws

        with mock_aws():
            client = boto3.client("s3", region_name="us-east-1")
            client.create_bucket(Bucket="model-fixtures")
            store = S3Store("s3://model-fixtures/project", client)
            ref = self.publish(store)
            self.cfg = replace(self.cfg, source=ref.manifest.rsplit("/", 1)[0], manifest_digest=ref.digest)
            self.assertEqual(self.resolve().digest, ref.digest)
            # The tokenizer worker must still succeed when retrieving weights would fail.
            prefix = ref.manifest.split("model-fixtures/")[1].rsplit("/", 1)[0]
            client.delete_object(Bucket="model-fixtures", Key=prefix + "/files/one.safetensors")
            self.assertFalse((self.resolve(tokenizer_only=True).path / "one.safetensors").exists())
            with self.assertRaises(FileNotFoundError):
                resolve_model(self.cfg, self.work / "fresh")

    @unittest.skipUnless(find_spec("huggingface_hub"), "install meftune[inputs]")
    def test_hub_pins_symbolic_revision_before_acquisition(self):
        cfg = replace(self.cfg, source="org/checkpoint", revision="stable")
        with (
            patch("huggingface_hub.HfApi.model_info") as info,
            patch("huggingface_hub.snapshot_download", return_value=str(self.path)) as snapshot,
        ):
            info.return_value.sha = "f" * 40
            model = resolve_model(cfg, self.cache)
        self.assertEqual(model.revision, "f" * 40)
        info.assert_called_once_with("org/checkpoint", revision="stable")
        snapshot.assert_called_once_with(
            "org/checkpoint", revision="f" * 40, local_files_only=False, allow_patterns=None
        )
