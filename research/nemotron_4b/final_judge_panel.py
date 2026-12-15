"""Prepare a matched Claude judge panel from a run's committed final checkpoint predictions."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from meftune.artifacts.manifest import ArtifactRef, load_ref, materialize
from meftune.artifacts.store import digest, encoded, write_bytes, write_json
from meftune.orchestration.eval_history import training_destination
from meftune.studies.optimize import read_output
from research.nemotron_4b.claude_judge import load_panel


def prepare(workspace, destination, base_config):
    ledger = json.loads((workspace / "ledger.json").read_bytes())
    plan = json.loads((workspace / "plan.json").read_bytes())
    if ledger["status"] != "succeeded" or plan["fingerprint"] != ledger["plan_fingerprint"]:
        raise ValueError("Expected a committed run with its original plan")
    stages = {s["id"]: s for s in ledger["stages"]}

    def output(stage, name):
        _, manifest = load_ref(ArtifactRef(**stages[stage]["manifest"]))
        return ArtifactRef(**manifest["outputs"][name])

    final = output("fit", "final_model")
    checkpoints = read_output(ledger, "fit", "checkpoint_index", "index.json")["checkpoints"]
    entry, = [ck for ck in checkpoints if ck.get("model") and ck["model"]["digest"] == final.digest]
    if entry["step"] != max(ck["step"] for ck in checkpoints):
        raise ValueError("Final model does not belong to the final optimizer step")
    fit = next(s for s in plan["stages"] if s["id"] == "fit")
    decode = next(s for s in plan["stages"] if s["id"] == "decode")
    if decode["settings"]["max_new_tokens"] != 16384:
        raise ValueError("Expected the matched 16k generation budget")
    cfg = yaml.safe_load(base_config.read_bytes())
    reference = load_panel(cfg, "16k", None)
    entity = cfg["tracking"]["run"].split("/")[0]
    target = training_destination(workspace, ledger, fit, entry, entity)
    predictions = output("decode", "predictions")
    scores = output("score", "scores")
    metrics = read_output(ledger, "score", "metrics", "metrics.json")
    endpoint, = [e for e in metrics["endpoints"] if e["source_id"] == "nemotron"
                 and e["checkpoint_id"] == final.digest and e["decoding_profile"] == "greedy"]
    with TemporaryDirectory() as tmp:
        pred_dir, score_dir = Path(tmp) / "pred", Path(tmp) / "score"
        materialize(predictions, pred_dir)
        materialize(scores, score_dir)
        manifest = json.loads((pred_dir / "manifest.json").read_bytes())
        if manifest["prompt_digest"] != cfg["prompt_digest"]:
            raise ValueError("Prompt digest differs from the plain SFT evaluation")

        def indexed(paths):
            rows = {}
            for path in paths:
                with path.open("rb") as source:
                    for line in source:
                        r = json.loads(line)
                        if (r["checkpoint_id"], r["source_id"], r["decoding_profile"], r["draw_id"]) != (
                                final.digest, "nemotron", "greedy", "0"):
                            continue
                        sid = r["sample_id"]
                        if sid in rows or sid not in reference or r["problem_id"] != reference[sid]["problem_id"]:
                            raise ValueError("Duplicate or unregistered prediction or score")
                        rows[sid] = r
            if rows.keys() != reference.keys():
                raise ValueError("Incomplete panel for the final model")
            return rows

        generated = indexed(pred_dir / (s + ".jsonl") for s in manifest["shards"])
        grades = indexed([score_dir / "items.jsonl"])
        rows = []
        for sid, ref in reference.items():
            g, pred = grades[sid], generated[sid]
            grade = g["status"]
            if grade == "scored":
                grade = "correct" if g["metrics"]["accuracy"] else "incorrect"
            if (grade == "invalid_reference") != (ref["symbolic_grade"] == "invalid_reference"):
                raise ValueError(f"Reference eligibility changed on {sid}")
            rows.append({"sample_id": sid, "problem_id": ref["problem_id"], "question": ref["problem"],
                         "reference": ref["expected_answer"],
                         "16k": {"grade": grade, "completion": pred["completion"], "finish_reason": pred["finish_reason"]}})
    if len(rows) != endpoint["draws"] or sum(r["16k"]["grade"] == "correct" for r in rows) != endpoint["correct"]:
        raise ValueError("Final predictions do not reproduce the published symbolic counts")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination.resolve() / "predictions.jsonl"
    payload = b"".join(encoded(row) + b"\n" for row in rows)
    write_bytes(path, payload)
    cfg.update(predictions=str(path), predictions_sha256=digest(payload))
    cfg["tracking"].update(run=target, group=ledger["run_id"], step=entry["step"], checkpoint=final.digest)
    write_json(destination / "judge.json", cfg)
    write_json(destination / "source.json", {"predictions": predictions.manifest, "scores": scores.manifest,
               "fit": final.manifest, "checkpoint": final.digest, "prompt_digest": manifest["prompt_digest"]})
    return target


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("training_workspace", type=Path, help="Directory containing the original plan.json and ledger.json")
    p.add_argument("output", type=Path)
    p.add_argument("--base-config", type=Path, default=Path(__file__).with_name("claude_judge.yaml"))
    args = p.parse_args()
    print(prepare(args.training_workspace, args.output, args.base_config))
