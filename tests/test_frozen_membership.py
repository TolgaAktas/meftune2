"""Verify the registered real-data evidence without acquiring model weights or reading predictions."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("pyarrow"), "install meftune[inputs]")
class FreezeTests(unittest.TestCase):
    def test_registered_memberships_and_search(self):
        import pyarrow.parquet as pq
        import yaml

        repo = Path(__file__).resolve().parents[1]
        root = repo / "research/nemotron_4b"
        out = root / "memberships"
        report = json.loads((out / "manifest.json").read_text())
        protocol = yaml.safe_load((root / "protocol.yaml").read_text())
        sweep = repo / protocol["search_config"]
        self.assertEqual(
            sha256(sweep.read_bytes()).hexdigest(), report["search_sha256"]
        )
        self.assertEqual(
            sha256((root / "protocol.yaml").read_bytes()).hexdigest(),
            report["protocol_sha256"],
        )
        rows, groups = {}, {}
        for name, info in report["splits"].items():
            path = out / (name + ".parquet")
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), info["sha256"])
            table = pq.read_table(path)
            rows[name] = table["uuid"].to_pylist()
            groups[name] = set(table["group"].to_pylist())
            self.assertEqual(len(set(rows[name])), info["rows"])
            self.assertEqual(len(groups[name]), info["groups"])
            self.assertLessEqual(
                max(table["tokens"].to_pylist()), protocol["length_limit"]
            )
            if name == "development":
                self.assertEqual(
                    sum(table["gradeable"].to_pylist()), report["development_eligible"]
                )
        self.assertTrue(
            groups["train"].isdisjoint(groups["holdout"] | groups["excluded_overlap"])
        )
        self.assertTrue(groups["holdout"].isdisjoint(groups["excluded_overlap"]))
        self.assertEqual(rows["tune"], rows["train"][:protocol["tuning_samples"]])
        self.assertEqual(len(rows["tune"]), yaml.safe_load(sweep.read_text())["training_samples"])
        full = set(rows["full_sft"])
        self.assertEqual(full, set(rows["train"]) | set(rows["holdout"]) | set(rows["excluded_overlap"]))
        self.assertLessEqual(set(rows["tune"]) | set(rows["development"]), full)
        for binding, roster in (("tune", "tune"), ("dev", "development")):
            self.assertEqual(yaml.safe_load(sweep.read_text())["registered_rosters"][binding],
                             report["splits"][roster]["sha256"])
        tune = set(rows["tune"])
        self.assertEqual([x for x in rows["train"] if x in tune], rows["tune"])
        self.assertLessEqual(set(rows["development"]), set(rows["holdout"]))
        self.assertEqual(len(groups["development"]), protocol["panel_groups"])
        self.assertGreaterEqual(
            report["development_eligible"], protocol["minimum_gradeable"]
        )
        self.assertEqual(
            sum(len(rows[k]) for k in ["train", "holdout", "excluded_overlap"]), 208696
        )
