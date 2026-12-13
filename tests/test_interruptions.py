import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from meftune.artifacts.store import write_json
from meftune.infrastructure.interruptions import collect, recover_node_loss, respond


class WarningTests(unittest.TestCase):
    def test_duplicate_events_wait_for_handoff_and_requeue_once(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            alloc = root / "allocations/0"
            inbox = root / "inbox"
            write_json(
                alloc / "hosts/i-ab.json",
                {"instance": "i-ab", "node": "gpu1", "start": 100},
            )
            event = {
                "id": "event-1",
                "detail-type": "EC2 Spot Instance Interruption Warning",
                "source": "aws.ec2",
                "time": "1970-01-01T00:01:45Z",
                "detail": {"instance-id": "i-ab"},
            }
            sqs = Mock()
            sqs.receive_message.return_value = {
                "Messages": [
                    {"Body": json.dumps(event), "ReceiptHandle": str(i)}
                    for i in range(2)
                ]
            }
            with patch("boto3.client", return_value=sqs):
                collect("queue", inbox)
            self.assertEqual(sqs.delete_message.call_count, 2)
            self.assertEqual(len(list(inbox.rglob("*.json"))), 1)
            write_json(
                inbox / "i-ab/older.json",
                {**event, "id": "old", "time": "1970-01-01T00:00:50Z"},
            )
            cmd = Mock(return_value="JobState=RUNNING Restarts=0")
            respond(root, inbox, "13", 0, cmd, now=110, grace_seconds=50)
            cmd.assert_not_called()
            self.assertEqual(
                len(json.loads((alloc / "spot.json").read_bytes())["events"]), 1
            )
            write_json(alloc / "safe.json", {"step": 2})
            respond(root, inbox, "13", 0, cmd, now=115)
            respond(root, inbox, "13", 0, cmd, now=116)
            self.assertEqual(
                sum(
                    c.args[0][:2] == ["scontrol", "requeue"] for c in cmd.call_args_list
                ),
                1,
            )

    def test_warning_deadline_and_reconciliation_after_lost_ack(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for generation in [0, 1]:
                write_json(
                    root / f"allocations/{generation}/spot.json", {"deadline": 90}
                )
                cmd = Mock(return_value="JobState=PENDING Restarts=1")
                respond(root, root / "inbox", "7", generation, cmd, now=100)
                self.assertEqual(cmd.call_count, 1 if generation == 0 else 2)
            cmd = Mock(return_value="JobState=NODE_FAIL Restarts=2")
            self.assertTrue(recover_node_loss(root, "7", 3, cmd))
            self.assertFalse(recover_node_loss(root, "7", 3, cmd))
            self.assertEqual(
                sum(
                    c.args[0][:2] == ["scontrol", "requeue"] for c in cmd.call_args_list
                ),
                1,
            )
            for state in [
                "FAILED",
                "CANCELLED",
                "TIMEOUT",
                "OUT_OF_MEMORY",
                "COMPLETED",
            ]:
                cmd = Mock(return_value=f"JobState={state} Restarts=0")
                self.assertFalse(recover_node_loss(root, "7", 3, cmd))
                self.assertEqual(cmd.call_count, 1)
            self.assertFalse(
                recover_node_loss(
                    root, "7", 3, Mock(return_value="JobState=NODE_FAIL Restarts=3")
                )
            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class CollectiveRecoveryTests(unittest.TestCase):
    def test_abrupt_death_mid_collective_replays_next_update(self):
        script = Path(__file__).parent / "fixtures/collective_recovery.py"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ["reference", "interrupt", "resume"]:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(script.resolve()),
                        tmp,
                        mode,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=100,
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                )
                if mode == "interrupt":
                    self.assertNotEqual(result.returncode, 0)
                    self.assertTrue(
                        (
                            root
                            / "allocations/0/checkpoint_jobs/000000000002/collective-entered"
                        ).exists(),
                        result.stderr,
                    )
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
            for rank in range(2):
                expected = json.loads(
                    (root / f"reference/rank-{rank}.json").read_bytes()
                )
                actual = json.loads((root / f"resume/rank-{rank}.json").read_bytes())
                self.assertEqual(actual["sample"], 2 + rank)
                self.assertEqual(actual, expected)
