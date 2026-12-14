"""Drive the installed CLI. Faults run in disposable child processes only."""

import json
import os
import signal
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.publisher import StagePublisher
from meftune.artifacts.store import Conflict, LocalStore

CLI = str(Path(sysconfig.get_path("scripts")) / "meftune")


def read(path):
    return json.loads(path.read_bytes())


def wait_until(condition):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.025)
    raise AssertionError("Timed out waiting for the recovery boundary")


def stop(process):
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


# Pause after the worker closed its files and the store accepted the conditional publication.
BEFORE_MANIFEST = """
from pathlib import Path
from time import sleep
from meftune.artifacts.publisher import StagePublisher
def stop_before_manifest(self, manifest):
    Path("sealed").touch()
    sleep(60)
StagePublisher._finish = stop_before_manifest
"""

BEFORE_UPLOAD = """
from pathlib import Path
from time import sleep
from meftune.artifacts.publisher import StagePublisher
def stop_before_upload(self, *args):
    Path("inventory-ready").touch()
    sleep(60)
StagePublisher.publish = stop_before_upload
"""

# The fixture writes its normal output and then holds the worker alive until released.
WAITING_WORKER = """
import sys, time
from pathlib import Path
from meftune.infrastructure.worker import main
from meftune.stages.fixtures import WriteText
original = WriteText.run
def paused(self, context, inputs):
    result = original(self, context, inputs)
    Path("worker-ready").touch()
    while not Path("release").exists():
        time.sleep(0.025)
    return result
WriteText.run = paused
sys.exit(main())
"""

# Stop the controller after spawning but before its first PID ledger write.
AFTER_SPAWN = f"""
import subprocess, sys, time
from pathlib import Path
original = subprocess.Popen
def paused(command, **kwargs):
    worker = original([sys.executable, "-c", {WAITING_WORKER!r}, *command[-2:]], **kwargs)
    Path("child-pid").write_text(str(worker.pid))
    time.sleep(60)
    return worker
subprocess.Popen = paused
"""


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        tracking = patch.dict(os.environ, {"WANDB_MODE": "disabled"})
        tracking.start()
        self.addCleanup(tracking.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.run_dir = self.root / "run_artifacts" / "test"
        self.run_args = ["run", "--experiment", "local_handoff", "--run-id", "test"]

    def cli(self, *args, check=True):
        return subprocess.run(
            [CLI, *args], cwd=self.root, capture_output=True, text=True, timeout=20, check=check
        )

    def start_fault(self, code, marker):
        script = textwrap.dedent(code) + "\nfrom meftune.cli import main\nraise SystemExit(main())"
        proc = subprocess.Popen(
            [sys.executable, "-c", script, *self.run_args],
            cwd=self.root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(stop, proc)
        self.addCleanup((self.root / "release").touch)
        wait_until(lambda: (self.root / marker).exists())
        return proc

    def current(self):
        return json.loads(self.cli("status", "test").stdout)

    def assert_handoff(self, ledger, producer_attempts=1):
        self.assertEqual(ledger["status"], "succeeded")
        producer, consumer = ledger["stages"]
        self.assertEqual([len(s["attempts"]) for s in (producer, consumer)], [producer_attempts, 1])
        _, stage = load_ref(ArtifactRef(**producer["manifest"]))
        source = stage["outputs"]["text"]
        _, received = load_ref(ArtifactRef(**consumer["manifest"]))
        self.assertEqual(received["producer"]["input_digests"], {"source": [source["digest"]]})
        store, receipt = load_ref(ArtifactRef(**received["outputs"]["receipt"]))
        self.assertEqual(received["counters"]["records"], 1)
        with store.reader("files/" + receipt["files"][0]["path"]) as data:
            self.assertEqual(
                json.load(data), {"input_digest": source["digest"], "text": "MEFTune local handoff"}
            )
        self.assertEqual(self.current(), ledger)
        self.assertEqual(json.loads(self.cli("resume", "test").stdout), ledger)

    def test_normal_run_external_store_and_existing_id(self):
        ledger = json.loads(self.cli(*self.run_args, "--", "artifact_root=published").stdout)
        self.assert_handoff(ledger)
        self.assertTrue((self.root / "published/test/00_produce/output/manifest.json").is_file())
        self.assertTrue((self.run_dir / "config/resolved.yaml").is_file())
        self.assertIn("already exists", self.cli(*self.run_args, check=False).stderr)
        plan = self.run_dir / "plan.json"
        changed = read(plan)
        changed["stages"][0]["settings"]["text"] = "changed"
        plan.write_text(json.dumps(changed))
        self.assertIn("fingerprint mismatch", self.cli("resume", "test", check=False).stderr)

    def test_recover_after_seal_before_public_manifest(self):
        controller = self.start_fault(BEFORE_MANIFEST, "sealed")
        ledger = self.current()
        producer, consumer = ledger["stages"]
        self.assertEqual(producer["status"], "publishing")
        self.assertEqual(consumer["attempts"], [])
        stage_dir = self.run_dir / producer["path"]
        self.assertEqual(len(list(stage_dir.glob("attempts/*/result.json"))), 1)
        self.assertFalse((stage_dir / "output/manifest.json").exists())
        self.assertIn("Active controller", self.cli("resume", "test", check=False).stderr)
        stop(controller)
        self.assert_handoff(json.loads(self.cli("resume", "test").stdout))

    def test_reattach_after_launch_before_handle_is_recorded(self):
        controller = self.start_fault(AFTER_SPAWN, "worker-ready")
        pid = int((self.root / "child-pid").read_text())
        self.assertNotIn("pid", self.current()["stages"][0]["attempts"][0])
        stop(controller)
        with subprocess.Popen([CLI, "resume", "test"], cwd=self.root, stdout=subprocess.PIPE) as replacement:
            try:
                wait_until(
                    lambda: read(self.run_dir / "ledger.json")["stages"][0]["attempts"][0].get("pid") == pid
                )
            finally:
                (self.root / "release").touch()
            output, _ = replacement.communicate(timeout=15)
        self.assertEqual(replacement.returncode, 0)
        self.assert_handoff(json.loads(output))

    def test_recompute_changed_output_before_publication(self):
        controller = self.start_fault(BEFORE_UPLOAD, "inventory-ready")
        stop(controller)
        stage = self.run_dir / "00_produce"
        (closed,) = stage.glob("attempts/*/payload/message.txt")
        closed.write_text("corrupt")
        self.assertFalse((stage / "output/manifest.json").exists())
        ledger = json.loads(self.cli("resume", "test").stdout)
        self.assertIn("Closed file changed", ledger["stages"][0]["attempts"][0]["error"])
        self.assert_handoff(ledger, producer_attempts=2)

    def test_dead_worker_fenced_and_partial_output_ignored(self):
        controller = self.start_fault(AFTER_SPAWN, "worker-ready")
        old = self.current()["stages"][0]["attempts"][0]["attempt_id"]
        stop(controller)
        os.kill(int((self.root / "child-pid").read_text()), signal.SIGKILL)
        ledger = json.loads(self.cli("resume", "test").stdout)
        self.assert_handoff(ledger, producer_attempts=2)
        failed, accepted = ledger["stages"][0]["attempts"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("without a closed result", failed["error"])
        self.assertEqual(accepted["previous_fence"], old)
        stale = StagePublisher(LocalStore(self.run_dir.parent), "test/00_produce")
        with self.assertRaises(Conflict):
            stale.recover(old)

    def test_external_input_retried_after_missing_payload_restored(self):
        original = json.loads(self.cli(*self.run_args).stdout)
        _, stage = load_ref(ArtifactRef(**original["stages"][0]["manifest"]))
        ref = stage["outputs"]["text"]
        path = Path(ref["manifest"])
        # Use a portable relative manifest and resume from a different working directory.
        ref["manifest"] = str(path.relative_to(self.root))
        config = self.root / "configs/experiments/external.yaml"
        config.parent.mkdir(parents=True)
        config.write_text(
            "# @package _global_\n"
            + json.dumps(
                {
                    "run_root": "run_artifacts",
                    "tracking": {"project": "meftune2"},
                    "artifacts": {"saved": ref},
                    "stages": [
                        {
                            "kind": "fixture_read",
                            "id": "consume",
                            "resources": {"queue": "cpu", "nodes": 1},
                            "inputs": {"source": "config://artifacts.saved"},
                        }
                    ],
                }
            )
        )
        payload = path.parent / "files/message.txt"
        data = payload.read_bytes()
        payload.unlink()
        failure = self.cli(
            "run", "--experiment", "external", "--config-dir", "configs", "--run-id", "external", check=False
        )
        self.assertEqual(failure.returncode, 2)
        entry = json.loads(self.cli("status", "external").stdout)["stages"][0]
        self.assertIn("message.txt", entry["attempts"][0]["error"])
        self.assertNotIn("manifest", entry)
        payload.write_bytes(data)
        restored = subprocess.run(
            [CLI, "resume", "external", "--run-root", str(self.run_dir.parent)],
            cwd=config.parent,
            capture_output=True,
            check=True,
            text=True,
            timeout=15,
        )
        record = json.loads(restored.stdout)["stages"][0]
        self.assertEqual([a["status"] for a in record["attempts"]], ["failed", "succeeded"])
        _, manifest = load_ref(ArtifactRef(**record["manifest"]))
        self.assertEqual(manifest["producer"]["input_digests"], {"source": [ref["digest"]]})
