import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meftune.artifacts.checkpoints import (
    CheckpointQueue,
    controller_publisher,
    publish_job,
    selection,
)
from meftune.artifacts.store import ArtifactError
from meftune.configuration.compose import compose_experiment


class QueueTests(unittest.TestCase):
    def test_retention_and_crashed_publisher(self):
        policy = compose_experiment("sft_only").stages[-1].checkpoints
        policy["hf"].update(every_k_periodic_saves=2, pin_steps=[3])
        self.assertFalse(selection(policy, 1, 1, False)["export"])
        self.assertTrue(
            all(selection(policy, n, 1, False)["export"] for n in (2, 3, 4))
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = CheckpointQueue(
                root / "queue",
                root / "durable",
                "run/fit/a",
                {"run_id": "r"},
                policy,
                1,
            )
            save = root / "checkpoint-2"
            save.mkdir()
            for n in [
                "model.safetensors",
                "optimizer.pt",
                "scheduler.pt",
                "trainer_state.json",
                "rng_state.pth",
                "config.json",
                "tokenizer.json",
            ]:
                (save / n).write_bytes(b"{}")
            with patch(
                "meftune.artifacts.checkpoints.publish_directory",
                side_effect=OSError("disconnect"),
            ):
                queue.enqueue(save, 2, 1, False)
                with self.assertRaisesRegex(OSError, "disconnect"):
                    queue.finish()
            (job,) = list((root / "queue").iterdir())
            self.assertFalse((job / "committed.json").exists())
            self.assertTrue((job / "native/model.safetensors").is_file())
            ref = publish_job(job)
            self.assertEqual(ref, publish_job(job))
            self.assertFalse((job / "native").exists())
            self.assertTrue(Path(ref["model"]["manifest"]).is_file())
            self.assertEqual(
                json.loads((job / "committed.json").read_text())["step"], 2
            )
            policy["max_staged_bytes"] = 1
            limited = CheckpointQueue(
                root / "limited", root / "durable", "r/b", {}, policy, 1
            )
            with self.assertRaisesRegex(ArtifactError, "staging bytes"):
                limited.enqueue(save, 3, 1, False)
            (save / "rng_state.pth").unlink()
            with self.assertRaisesRegex(ArtifactError, "rng"):
                limited.enqueue(save, 3, 1, False)
            self.assertEqual(limited.finish(), [])

    def test_head_publishes_after_gpu_handoff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save = root / "training/checkpoint-1"
            save.mkdir(parents=True)
            for name in (
                "pytorch_model.bin",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "trainer_state.json",
                "config.json",
                "tokenizer.json",
            ):
                (save / name).write_bytes(b"{}")
            queue = CheckpointQueue(
                root / "allocations/0/checkpoint_jobs",
                root / "durable",
                "fit/a",
                {},
                compose_experiment("sft_only").stages[-1].checkpoints,
                1,
                controller_owned=True,
            )
            queue.enqueue(save, 1, 1, True)
            job = queue.root / "000000000001"
            self.assertTrue((job / "job.json").is_file())
            self.assertFalse((job / "committed.json").exists())
            # The GPU can drop its original files before the head is even attached.
            (save / "pytorch_model.bin").unlink()
            with controller_publisher(root, 0.01):
                (entry,) = queue.finish()
            self.assertEqual(entry["step"], 1)
            self.assertTrue(Path(entry["model"]["manifest"]).is_file())
