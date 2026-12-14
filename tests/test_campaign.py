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
            sweep = root / "sweep.json"
            sweep.write_text(json.dumps({"paired_candidates": []}))
            binding_file = root / "bindings.json"
            binding_file.write_bytes(encoded(bindings))
            with patch.object(campaign, "run_study", return_value={"meftune": "a"*64}) as run, patch.object(campaign, "reconcile") as reconcile:
                for _ in range(2):
                    campaign.campaign(binding_file, root / "study", [f"run_root={root}/runs", "deployment.backend=slurm", f"deployment.shared_root={root}", f"deployment.image_release={root}/release.json"], [], sweep)
                self.assertEqual([c.kwargs.get("candidate_index") for c in run.call_args_list], [11, None, 11, None])
                self.assertEqual(reconcile.call_args_list[0], reconcile.call_args_list[1])
                self.assertEqual(len(list((root / "runs").glob("full-meftune-*"))), 1)
                bindings["train"] = bindings["tune"]
                binding_file.write_bytes(encoded(bindings))
                with self.assertRaisesRegex(ValueError, "Wrong registered input for train"):
                    campaign.campaign(binding_file, root / "study", [], [], sweep)
                self.assertEqual(run.call_count, 4)


class PreparedCacheTests(unittest.TestCase):
    def test_checks_content_before_reusing_cache(self):
        from research.nemotron_4b.warm_cache import warm

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "files"
            src.mkdir()
            key = "b" * 64
            payloads = {"preparation.json": encoded({"cache_key": key}), "documents.parquet": b"prepared"}
            files = []
            for name, content in payloads.items():
                (src / name).write_bytes(content)
                files.append({"path": name, "sha256": digest(content), "size": len(content)})
            manifest = root / "artifact.json"
            content = encoded({"schema_version": 1, "kind": "prepared_sft", "files": files})
            manifest.write_bytes(content)
            bindings = root / "prepared.json"
            bindings.write_bytes(encoded({"prepared_train": {
                "kind": "prepared_sft", "manifest": str(manifest), "digest": digest(content)
            }}))
            warm(bindings, root)
            warm(bindings, root)
            (root / ".cache/prepared_sft" / key / "documents.parquet").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Existing cache entry differs"):
                warm(bindings, root)
