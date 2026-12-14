import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from meftune.artifacts.manifest import (
    ArtifactRef,
    capture_outputs,
    load_ref,
    materialize,
)
from meftune.artifacts.publisher import StagePublisher
from meftune.artifacts.store import (
    ArtifactError,
    Conflict,
    LocalStore,
    S3Store,
    digest,
    measure,
)
from meftune.orchestration.contracts import StageResult

try:
    from moto import mock_aws
except ImportError:
    mock_aws = None


class PublicationCases:
    """Run the same publication and fencing contract against both storage backends."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        directory = self.work / "data"
        directory.mkdir()
        self.file = directory / "sample"
        self.file.write_bytes(b"closed payload")
        self.store = self.make_store()
        self.publisher = StagePublisher(self.store, "run/00_producer")
        self.expected = {"train": "data"}
        self.inventory = capture_outputs(
            self.work, self.expected, StageResult({"train": "data"}, {"rows": 1})
        )
        self.owner = {
            "fence": "first",
            "run_id": "run",
            "stage_id": "producer",
            "attempt_id": "first",
            "plan_fingerprint": "cfg",
            "code_fingerprint": "code",
            "input_digests": {},
        }
        self.publisher.begin("first")

    def publish(self, owner=None):
        return self.publisher.publish(owner or self.owner, self.work, self.expected, self.inventory)

    def test_replay_integrity_and_typed_materialization(self):
        ref = self.publish()
        self.assertEqual(self.publish(), ref)
        self.assertEqual(self.publisher.recover("first"), ref)
        _, committed = load_ref(ref)
        train = ArtifactRef(**committed["outputs"]["train"])
        self.assertEqual(
            load_ref(train)[1]["files"], [{"path": "sample", "size": 14, "sha256": digest(b"closed payload")}]
        )
        materialize(train, self.work / "inputs")
        self.assertEqual((self.work / "inputs/sample").read_bytes(), self.file.read_bytes())
        with self.assertRaises(ArtifactError):
            load_ref(replace(train, kind="model"))
        with self.assertRaises(ArtifactError):
            load_ref(replace(train, digest="invalid"))
        with self.assertRaises(ArtifactError):
            load_ref(replace(train, manifest=train.manifest + ".absent"))
        self.inventory["counters"]["rows"] = 2
        with self.assertRaises(Conflict):
            self.publish()

    def test_stale_writer_loses_fence_during_upload(self):
        # The previous owner already passed the fence check. A newer attempt wins before it can seal.
        def expire(key, source, size, sha256):
            self.publisher.begin("retry", previous="first")
            original(key, source, size, sha256)

        original = self.store.create_file
        with patch.object(self.store, "create_file", side_effect=expire), self.assertRaises(Conflict):
            self.publish()
        self.assertEqual(self.store.read_version(self.publisher.manifest), (None, None))
        owner = dict(self.owner, fence="retry", attempt_id="retry")
        accepted = self.publish(owner)
        self.assertEqual(load_ref(accepted)[1]["producer"], owner)
        with self.assertRaises(Conflict):
            self.publish()
        with self.assertRaises(Conflict):
            self.publisher.begin("another", previous="retry")
        self.assertEqual(accepted, self.publisher.recover("retry"))

    def test_named_parquet_is_recoverable_after_seal(self):
        self.inventory["public_files"] = {"sft/train.parquet": ["train", "sample"]}
        with (
            patch.object(self.store, "publish_copy", side_effect=OSError("copy interrupted")),
            self.assertRaises(OSError),
        ):
            self.publish()
        self.assertEqual(self.store.read_version(self.publisher.manifest), (None, None))
        ref = self.publisher.recover("first")
        public = "run/00_producer/output/sft/train.parquet"
        self.assertEqual(self.store.read_version(public)[0], b"closed payload")
        self.assertEqual(self.publisher.recover("first"), ref)
        self.assertEqual(
            load_ref(ref)[1]["public_files"]["sft/train.parquet"]["sha256"], digest(b"closed payload")
        )

    def test_interrupted_upload_retries_closed_inventory(self):
        with (
            patch.object(self.store, "create_file", side_effect=OSError("upload interrupted")),
            self.assertRaises(OSError),
        ):
            self.publish()
        self.assertIsNone(self.publisher.recover("first"))
        self.assertEqual(self.store.read_version(self.publisher.manifest), (None, None))
        self.assertEqual(self.publish(), self.publisher.recover("first"))

    def test_changed_closed_file_and_immutable_collision(self):
        self.file.write_bytes(b"changed length")
        # Preexisting conflicting content must never be accepted for this immutable object key.
        payload_key = "run/00_producer/output/artifacts/first/train/files/sample"
        self.store.create_file(payload_key, self.file, 14, digest(self.file.read_bytes()))
        self.file.write_bytes(b"closed payload")
        with self.assertRaises(Conflict):
            self.publish()
        self.assertIsNone(self.publisher.recover("first"))
        self.file.write_bytes(b"truncated")
        with self.assertRaises(ArtifactError):
            self.publish()

    def test_missing_output_and_unsafe_filenames(self):
        invalid = {"outputs": {}, "counters": {}}
        with self.assertRaises(ArtifactError):
            self.publisher.publish(self.owner, self.work, self.expected, invalid)
        self.inventory["outputs"]["train"]["files"][0]["path"] = "../sample"
        with self.assertRaises(ArtifactError):
            self.publish()
        self.assertIsNone(self.publisher.recover("first"))


class LocalPublicationTests(PublicationCases, unittest.TestCase):
    def make_store(self):
        return LocalStore(self.work / "objects")

    def test_corrupted_payload_rejected_by_reader(self):
        stage = self.publish()
        train = ArtifactRef(**load_ref(stage)[1]["outputs"]["train"])
        (Path(train.manifest).parent / "files/sample").write_bytes(b"changed")
        dest = self.work / "inputs"
        with self.assertRaisesRegex(ArtifactError, "checksum"):
            materialize(train, dest)
        self.assertFalse((dest / "sample").exists())


@unittest.skipUnless(mock_aws, "install meftune[test] for S3 contract tests")
class S3PublicationTests(PublicationCases, unittest.TestCase):
    def make_store(self):
        import boto3

        mocking = mock_aws()
        mocking.start()
        self.addCleanup(mocking.stop)
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="meftune-fixture")
        return S3Store("s3://meftune-fixture/campaign", client)

    def test_multipart_verify_and_abort_on_changed_source(self):
        large = self.work / "large"
        with large.open("wb") as f:
            for byte in range(4):
                f.write(bytes([byte]) * (16 * 1024**2))
            f.write(b"!")
        with large.open("rb") as src:
            size, sha = measure(src)
        second_sent = Event()
        send = self.store.client.upload_part

        def out_of_order(**request):
            if request["PartNumber"] == 1:
                self.assertTrue(second_sent.wait(10))
            reply = send(**request)
            if request["PartNumber"] == 2:
                second_sent.set()
            return reply

        with (
            patch.dict("os.environ", MEFTUNE_S3_UPLOAD_WORKERS="2"),
            patch.object(self.store.client, "upload_part", side_effect=out_of_order),
        ):
            self.store.create_file("shard", large, size, sha)
        with self.store.reader("shard") as stored:
            self.assertEqual(measure(stored), (size, sha))
        with self.assertRaisesRegex(ArtifactError, "changed"):
            self.store.create_file("failed", large, size, "0" * 64)
        self.assertEqual(self.store.read_version("failed"), (None, None))
        listing = self.store.client.list_multipart_uploads(Bucket=self.store.bucket)
        self.assertFalse(listing.get("Uploads"))
