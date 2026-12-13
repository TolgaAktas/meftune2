import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meftune.artifacts.store import digest, encoded
from research.nemotron_4b import campaign


class CampaignTests(unittest.TestCase):
    def test_registered_trials_then_full_sft_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = json.loads((Path(campaign.__file__).parent / "memberships/manifest.json").read_bytes())["splits"]
            bindings = {}
            for key, roster in {"tune": "tune", "dev": "development", "train": "full_sft"}.items():
                content = encoded({"schema_version": 1, "kind": "sft_data", "producer": {
                    "membership": roster, "fence": splits[roster]["sha256"]
                }})
                path = root / (key + ".json")
                path.write_bytes(content)
                bindings[key] = {"kind": "sft_data", "manifest": str(path), "digest": digest(content)}
            binding_file = root / "bindings.json"
            binding_file.write_bytes(encoded(bindings))
            with patch.object(campaign, "run_study", return_value={"meftune": "a"*64}) as run, patch.object(campaign, "reconcile") as reconcile:
                for _ in range(2):
                    campaign.campaign(binding_file, root / "study", [f"run_root={root}/runs", "deployment.backend=slurm", f"deployment.shared_root={root}", f"deployment.image_release={root}/release.json"], [])
                self.assertEqual([c.kwargs.get("candidate_index") for c in run.call_args_list], [11, None, 11, None])
                self.assertEqual(reconcile.call_args_list[0], reconcile.call_args_list[1])
                self.assertEqual(len(list((root / "runs").glob("full-meftune-*"))), 1)
                bindings["train"] = bindings["tune"]
                binding_file.write_bytes(encoded(bindings))
                with self.assertRaisesRegex(ValueError, "Wrong registered input for train"):
                    campaign.campaign(binding_file, root / "study", [], [])
                self.assertEqual(run.call_count, 4)
