import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meftune.artifacts.checkpoints import CheckpointQueue, publish_job, rotate_native
from meftune.artifacts.manifest import ArtifactRef, load_ref, materialize
from meftune.artifacts.retention import native_reader
from meftune.artifacts.store import ArtifactError, LocalStore
from meftune.configuration.compose import compose_experiment


class RetentionTests(unittest.TestCase):
    def exercise(self, root, archive):
        policy = compose_experiment("sft_only").stages[-1].checkpoints
        policy["native"].update(s3_keep_last=1, pin_steps=[2])
        policy["hf"]["every_k_periodic_saves"] = 1
        queue = CheckpointQueue(
            root / "jobs", archive, "run/fit/checkpoints/a", {}, policy, 1
        )
        data = root / "save"
        data.mkdir()
        for file in (
            "optimizer.pt",
            "scheduler.pt",
            "pytorch_model.bin",
            "rng_state.pth",
            "trainer_state.json",
            "config.json",
            "tokenizer.json",
        ):
            (data / file).write_bytes(b"{}")

        def checkpoint(step, final=False):
            queue.enqueue(data, step, 1, final)
            return queue.futures[-1].result()

        first = checkpoint(1)
        store, manifest = load_ref(ArtifactRef(**first["native"]))
        with native_reader(store, manifest):
            second = checkpoint(2)
            third = checkpoint(3, final=True)
            with store.reader("files/pytorch_model.bin") as stream:
                self.assertEqual(stream.read(), b"{}")
        rotate_native(queue.root)
        entries = queue.finish()
        self.assertIn("native_retired", entries[0])
        self.assertEqual(entries[0]["native"], first["native"])
        with (
            self.assertRaises(FileNotFoundError),
            store.reader("files/pytorch_model.bin"),
        ):
            self.fail("Retired native bytes survived")
        with self.assertRaisesRegex(ArtifactError, "retired"):
            materialize(ArtifactRef(**first["native"]), root / "obsolete")
        # The evaluation export, branch pin, and newest restart point are independently materializable.
        for index, ref in enumerate(
            [first["model"], second["native"], third["native"]]
        ):
            materialize(ArtifactRef(**ref), root / f"consumer{index}")
        self.assertEqual(publish_job(queue.root / "000000000001"), entries[0])

    def test_local_reader_fences_eviction_and_preserves_pins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.exercise(root, root / "archive")

    def test_s3_retention_honors_active_reader(self):
        try:
            import boto3
            from moto import mock_aws
        except ImportError:
            self.skipTest("install meftune[test]")
        with TemporaryDirectory() as tmp, mock_aws():
            boto3.client("s3", region_name="us-east-1").create_bucket(
                Bucket="meftune-retention-test"
            )
            self.exercise(Path(tmp), "s3://meftune-retention-test/owned")

    def test_interrupted_retirement_continues_from_claim(self):
        from meftune.artifacts.retention import retire

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "files").mkdir()
            for name in ("one", "two"):
                (root / "files" / name).write_bytes(b"x")
            store = LocalStore(root)
            manifest = {
                "managed_native": True,
                "files": [{"path": "one"}, {"path": "two"}],
            }

            def remove(key):
                if key.endswith("two"):
                    raise OSError("disconnected")
                (root / key).unlink()

            with (
                patch.object(store, "remove_file", side_effect=remove),
                self.assertRaises(OSError),
            ):
                retire(store, manifest)
            self.assertEqual(
                json.loads((root / "availability.json").read_bytes())["phase"],
                "retiring",
            )
            with (
                self.assertRaisesRegex(ArtifactError, "retired"),
                native_reader(store, manifest),
            ):
                self.fail("Retiring checkpoint accepted a new reader")
            self.assertTrue(retire(store, manifest))
            self.assertFalse((root / "files/two").exists())
