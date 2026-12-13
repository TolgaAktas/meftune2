import json
import shutil
import subprocess
import sysconfig
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

from meftune.configuration.compose import compose_experiment
from meftune.configuration.schema import SourceConfig
from meftune.data_mixture.mixture import curate
from meftune.data_mixture.nemotron_sft_math_v4 import NemotronSFTMath


class Lengths:
    def count_tokens(self, messages, *, generation=False):
        if generation:
            assert all(m["role"] != "assistant" for m in messages)
            return 2
        return int(messages[-1]["reasoning_content"])


def example(i, source, *, count=10, question=None):
    problem = question or f"Compute problem {i} from {source}"
    return {
        "uuid": f"{source}-{i}",
        "problem": problem,
        "dataset": "fixture",
        "source": source,
        "subset": "cot",
        "license": "cc-by",
        "expected_answer": "42",
        "messages": [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": "42", "reasoning_content": str(count)},
        ],
    }


@unittest.skipUnless(find_spec("pyarrow") and find_spec("math_verify"), "install meftune[inputs,grading]")
class CurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        self.mix = compose_experiment("sft_only").mixtures["sft"]
        self.mix.members["nemotron"].supported_stages = ["sft", "rl", "evaluate"]

    def dataset(self, name, rows):
        file = self.work / (name + ".jsonl")
        file.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return {"data_files": str(file)}

    def source(self, name, rows, *, weight=1, stages=None, split=None, **kwargs):
        return SourceConfig(
            "nemotron",
            weight,
            stages or ["sft"],
            split or ["train"],
            dataset_path="json",
            hf_kwargs=self.dataset(name, rows),
            **kwargs,
        )

    def read(self, out, *, workers=1, holdouts=(), mixtures=None):
        import pyarrow.parquet as pq

        paths, report = curate(
            mixtures or {"mix": self.mix},
            self.work / out,
            renderer=Lengths(),
            holdouts=holdouts,
            workers=workers,
        )
        return {k: pq.read_table(path).to_pylist() for k, path in paths.items()}, report

    def test_documented_routing_worker_parity_and_source_quotas(self):
        self.mix.max_samples = 1000
        self.mix.sources = [
            self.source(
                "worked",
                [example(i, "a") for i in range(1100)],
                weight=0.8,
                stages=["sft", "rl"],
                stage_ratios=[0.75, 0.25],
                split=["train", "validation"],
                split_ratios=[0.9, 0.1],
            ),
            self.source("questions", [example(i, "b") for i in range(350)], weight=0.2, stages=["rl"]),
        ]
        sets, report = self.read("one")
        again, parallel = self.read("two", workers=3)
        self.assertEqual(sets, again)
        self.assertEqual(report, parallel)
        self.assertEqual(
            {k: len(v) for k, v in sets.items()},
            {"sft/train": 540, "sft/validation": 60, "rl/train": 380, "rl/validation": 20},
        )
        self.assertEqual(report["sources"]["mix/1/nemotron"]["selected"], 200)
        self.assertEqual(report["destinations"]["sft/train"]["tokens"], 5400)
        self.assertEqual(report["destinations"]["rl/train"]["tokens"], 760)
        all_groups = [r["problem_id"] for rows in sets.values() for r in rows]
        self.assertEqual(len(set(all_groups)), 1000)
        for row in sets["rl/train"]:
            self.assertEqual([m["role"] for m in row["messages"]], ["user"])
            self.assertEqual(json.loads(row["verifier_json"]), {"expected_answer": "42"})

    def test_exhaustion_cap_and_exclusion_provenance(self):
        self.mix.max_tokens_per_sample = 8
        self.mix.max_samples = 8
        self.mix.sources = [
            self.source(
                "scarce", [example(0, "a"), example(1, "a", count=11)], weight=9, max_tokens_per_sample=10
            ),
            self.source(
                "plenty", [example(i, "b", count=8) for i in range(13)] + [example(13, "b", count=9)]
            ),
        ]
        full, report = self.read("full")
        self.assertEqual(len(full["sft/train"]), 8)
        self.assertEqual([s["selected"] for s in report["sources"].values()], [1, 7])
        self.mix.max_total_tokens = 26
        limited, report = self.read("limited")
        self.assertEqual(len(limited["sft/train"]), 3)
        self.assertEqual(report["destinations"]["sft/train"]["tokens"], 26)
        excluded = [
            json.loads(line)
            for line in (self.work / "limited/report/exclusions.jsonl").read_text().splitlines()
        ]
        self.assertEqual({r["uuid"] for r in excluded if r["reason"] == "over_token_limit"}, {"a-1", "b-13"})

    def test_group_precedence_across_mixtures_and_sample_dedup(self):
        row = example(0, "a")
        alt = deepcopy(row)
        alt["uuid"] = "another"
        alt["messages"][-1]["reasoning_content"] = "11"
        hold = example(1, "a")
        self.mix.sources = [self.source("a", [row, alt, hold, deepcopy(row), example(2, "a")])]
        eval_mix = replace(
            self.mix,
            sources=[self.source("eval", [example(0, "b", question=row["problem"])], split=["validation"])],
        )
        hold_id = NemotronSFTMath(self.mix.members["nemotron"], None).problem_key(hold["problem"])
        sets, report = self.read(
            "overlap", holdouts=[hold_id], mixtures={"train": self.mix, "eval": eval_mix}
        )
        self.assertEqual({k: len(v) for k, v in sets.items()}, {"sft/train": 1, "sft/validation": 1})
        counts = report["sources"]["train/0/nemotron"]["excluded"]
        self.assertEqual(counts, {"benchmark_overlap": 1, "duplicate_sample": 1, "destination_overlap": 2})
        self.mix.sources[0].split = ["train", "validation"]
        self.mix.sources[0].split_ratios = [0.5, 0.5]
        sets, _ = self.read("traces")
        self.assertTrue(
            any({"a-0", "another"} <= {r["source"]["uuid"] for r in rows} for rows in sets.values())
        )

    def test_installed_cli_publishes_public_parquet_and_manifest(self):
        import pyarrow.parquet as pq

        cfg = self.work / "configs"
        shutil.copytree(files("meftune.configs"), cfg)
        self.dataset("local", [example(i, "cli") for i in range(10)])
        (cfg / "experiments/local_curate.yaml").write_text("""# @package _global_
defaults: [curate_sft, _self_]
_curate:
  inputs: {mixtures: ['config://mixtures.sft']}
mixtures:
  sft:
    max_tokens_per_sample: null
    sources:
      - member: nemotron
        dataset_path: json
        hf_kwargs: {data_files: local.jsonl}
        weight: 1
        split: [train, validation]
        split_ratios: [0.8, 0.2]
        stages: sft
""")
        cli = str(Path(sysconfig.get_path("scripts")) / "meftune")
        proc = subprocess.run(
            [
                cli,
                "run",
                "--experiment",
                "local_curate",
                "--config-dir",
                str(cfg),
                "--run-id",
                "test",
                "--",
                "~_curate.inputs.model",
            ],
            cwd=self.work,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = self.work / "run_artifacts/test/00_curate/output"
        self.assertEqual(pq.read_table(out / "sft/train.parquet").num_rows, 8)
        self.assertEqual(pq.read_table(out / "sft/validation.parquet").num_rows, 2)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(set(manifest["outputs"]), {"sft/train", "sft/validation", "report"})
        report = json.loads((out / "curation.json").read_text())
        self.assertIsNone(report["destinations"]["sft/train"]["tokens"])
