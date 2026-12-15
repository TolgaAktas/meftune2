"""CPU scoring and denominator reconciliation for a committed prediction inventory."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.store import digest, encoded, relative, write_json
from meftune.data_mixture.base import evaluate_mixed
from meftune.data_mixture.schema import EvaluationRecord
from meftune.orchestration.contracts import StageResult
from meftune.stages.tasks import load_tasks


class Evaluate:
    def run(self, context, inputs):
        (ref,) = inputs.artifacts["predictions"]
        root = Path(ref.local_path)
        manifest = json.loads((root / "manifest.json").read_bytes())
        items, adapters = load_tasks(context, inputs, manifest["fewshot_seed"])
        if (
            digest(encoded([(x.key, x.prompt, x.stop) for x in items.values()]))
            != manifest["prompt_digest"]
        ):
            raise ValueError("Evaluation panel differs from the generation panel")
        seen = set()
        expected = {
            (s, i, c, p, d)
            for s, i in items
            for c in manifest["models"]
            for p, d in manifest["draws"]
        }
        out = Path(context.workspace)
        (out / "scores").mkdir()
        summaries = defaultdict(
            lambda: {
                "draws": 0,
                "eligible": 0,
                "correct": 0.0,
                "statuses": defaultdict(int),
            }
        )
        with (out / "scores/items.jsonl").open("wb") as scores:
            for shard, receipt in manifest["shards"].items():
                payload = (root / (relative(shard) + ".jsonl")).read_bytes()
                if (
                    digest(payload) != receipt["sha256"]
                    or len(payload.splitlines()) != receipt["count"]
                ):
                    raise ValueError("Missing or corrupt prediction shard")
                records = []
                for line in payload.splitlines():
                    pred = json.loads(line)
                    key = tuple(
                        pred[k]
                        for k in (
                            "source_id",
                            "sample_id",
                            "checkpoint_id",
                            "decoding_profile",
                            "draw_id",
                        )
                    )
                    if key in seen or key not in expected:
                        raise ValueError(f"Unexpected evaluation draw {key}")
                    seen.add(key)
                    item = items[key[:2]]
                    if pred["problem_id"] != item.problem_id:
                        raise ValueError("Problem group mismatch")
                    records.append(
                        EvaluationRecord(
                            item.sample_id,
                            key[4],
                            pred["completion"],
                            item.verifier,
                            item.source_id,
                            key[2],
                            key[3],
                        )
                    )
                for grade in evaluate_mixed(adapters, records):
                    item = items[grade.source_id, grade.sample_id]
                    scores.write(
                        encoded({**asdict(grade), "problem_id": item.problem_id})
                        + b"\n"
                    )
                    summary = summaries[
                        (grade.source_id, grade.checkpoint_id, grade.decoding_profile)
                    ]
                    summary["draws"] += 1
                    summary["statuses"][grade.status] += 1
                    if "accuracy" in grade.metrics:
                        summary["eligible"] += 1
                        summary["correct"] += grade.metrics["accuracy"]
        if expected != seen or len(seen) != manifest["rows"]:
            raise ValueError(f"Missing evaluation draws: {len(expected - seen)}")
        summary = [
            {
                "source_id": s,
                "checkpoint_id": c,
                "decoding_profile": p,
                **row,
                "accuracy": row["correct"] / row["eligible"]
                if row["eligible"]
                else None,
            }
            for (s, c, p), row in sorted(summaries.items())
        ]
        write_json(
            out / "metrics/metrics.json",
            {"endpoints": summary, "draws": len(seen), "prompt_digest": manifest["prompt_digest"]},
        )
        return StageResult(
            {"scores": "scores", "metrics": "metrics"}, {"draws": len(seen)}
        )
