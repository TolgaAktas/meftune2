"""Evaluate a final SFT checkpoint on the frozen plain-SFT public chat panel."""
import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from meftune.artifacts.manifest import ArtifactRef, load_ref, materialize
from meftune.artifacts.store import digest, encoded, open_store, write_bytes, write_json
from meftune.configuration.compose import adapter, compose_experiment
from meftune.configuration.schema import DatasetConfig, ExternalArtifact
from meftune.data_mixture.gsm8k import GSM8K
from meftune.data_mixture.math_grading import require_protocol, MathConfig
from meftune.data_mixture.schema import EvaluationRecord
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize
from meftune.orchestration.plan import build_plan
from meftune.studies.optimize import read_output


COUNTS = {"gsm8k": 1319, "math500": 500}
PANEL = "287b16b8ad2659e618bfb93e3983380dcf14e1af8395a0e31c64f5c381b7f236"
PROMPTS = "15114483e46f014060c9a379af48d87777e65b80fafcd1d44b4daaecc64ba8ee"


def read(path):
    return json.loads(path.read_bytes())


def output(ledger, stage, port):
    item, = [s for s in ledger["stages"] if s["id"] == stage and s["status"] == "succeeded"]
    return ArtifactRef(**load_ref(ArtifactRef(**item["manifest"]))[1]["outputs"][port])


def reference_config(reference):
    # Recompose the exact archived run, including the inference image and chat protocol.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "experiments"
        path.mkdir()
        (path / "public.yaml").write_text("# @package _global_\n" + (reference / "config/resolved.yaml").read_text())
        cfg = compose_experiment("public", config_dir=path.parent)
    plan = build_plan(cfg)
    if (plan.fingerprint != read(reference / "plan.json")["fingerprint"]
            or cfg.artifacts["benchmark"].digest != PANEL
            or cfg.stages[0].max_new_tokens != 16384):
        raise ValueError("Public evaluation configuration differs from the frozen reference")
    return cfg


def score_predictions(panel, predictions, checkpoint):
    import pyarrow.parquet as pq
    from lm_eval.tasks.hendrycks_math.utils import last_boxed_only_string
    from math_verify import LatexExtractionConfig, parse, verify

    manifest = read(predictions / "manifest.json")
    if (manifest["models"] != [checkpoint] or manifest["prompt_digest"] != PROMPTS
            or manifest["draws"] != [["greedy", "0"]] or manifest["rows"] != sum(COUNTS.values())):
        raise ValueError("Wrong checkpoint, prompt panel, decoding profile or prediction count")
    sources = read(panel / "sources.json")
    gsm = GSM8K(adapter(sources["gsm8k"], DatasetConfig, "gsm8k"), None)
    require_protocol(adapter(sources["math500"], MathConfig, "math500"))
    panel_rows = pq.read_table(panel / "test.parquet").to_pylist()
    examples = {(r["source_id"], r["sample_id"]): r for r in panel_rows}
    if len(examples) != len(panel_rows) or Counter(k[0] for k in examples) != COUNTS:
        raise ValueError("Incorrect public test split sizes")
    gsm_records, grades = [], {}
    extras = {key: Counter() for key in COUNTS}
    def latex(text):
        return parse(text, extraction_config=[LatexExtractionConfig()], extraction_mode="first_match")

    for shard in manifest["shards"]:
        with (predictions / (shard + ".jsonl")).open() as stream:
            for line in stream:
                r = json.loads(line)
                source, uid = r["source_id"], r["sample_id"]
                example = examples.pop((source, uid), None)
                if example is None:
                    raise ValueError(f"Duplicate or unregistered public prediction: {source}/{uid}")
                if (r["problem_id"], r["checkpoint_id"], r["decoding_profile"], r["draw_id"]) != (
                        example["problem_id"], checkpoint, "greedy", "0"):
                    raise ValueError("Prediction does not match the registered example and generation")
                _, marker, final = r["completion"].rpartition("</think>")
                final = final if marker else ""
                extras[source]["no_final_section"] += int(not marker)
                extras[source]["length_limited"] += int(r["finish_reason"] == "length")
                gold = json.loads(example["verifier_json"])
                if source == "gsm8k":
                    gsm_records.append(EvaluationRecord(uid, "0", final, gold, source, checkpoint, "greedy"))
                else:
                    ref = latex(r"\boxed{" + str(gold["expected_answer"]) + "}")
                    box = last_boxed_only_string(final) if final else None
                    pred = latex(box) if box else []
                    status = "invalid_reference" if not ref else "unparseable_prediction" if not pred else "scored"
                    grades[source, uid] = {"status": status, "correct": int(bool(ref and pred and verify(ref, pred)))}
    if examples:
        raise ValueError("Missing public test predictions")
    for r in gsm.evaluate(gsm_records):
        grades["gsm8k", r.sample_id] = {"status": r.status, "correct": int(r.metrics.get("accuracy", 0)),
                                       "flexible_numeric_correct": int(r.metrics.get("exact_match/flexible-extract", 0))}
    summary = []
    for source, total in COUNTS.items():
        rows = [v for (s, _), v in grades.items() if s == source]
        if len(rows) != total:
            raise ValueError("Missing public test grades")
        correct = sum(r["correct"] for r in rows)
        result = dict(source_id=source, checkpoint_id=checkpoint, decoding_profile="greedy",
                      draws=total, correct=correct, accuracy=correct/total,
                      statuses=dict(Counter(r["status"] for r in rows)), **extras[source])
        if source == "gsm8k":
            flex = sum(r["flexible_numeric_correct"] for r in rows)
            result.update(flexible_numeric_correct=flex, flexible_numeric_accuracy=flex/total)
        summary.append(result)
    return summary, [{"source": s, "sample_id": uid, **grades[s, uid]} for s, uid in sorted(grades)]


def evaluate(parent, reference, history, entity, *, prepare_only=False):
    ledger = read(parent / "ledger.json")
    parent_plan = read(parent / "plan.json")
    if ledger["plan_fingerprint"] != parent_plan["fingerprint"]:
        raise ValueError("Training ledger and plan differ")
    model = output(ledger, "fit", "final_model")
    entries = read_output(ledger, "fit", "checkpoint_index", "index.json")["checkpoints"]
    entry, = [c for c in entries if c.get("model") and c["model"]["digest"] == model.digest]
    if entry["step"] != max(c["step"] for c in entries):
        raise ValueError("Expected the final training checkpoint")
    fit = next(s for s in parent_plan["stages"] if s["id"] == "fit")
    target = history.training_destination(parent, ledger, fit, entry, entity)
    cfg = reference_config(reference)
    if parent_plan["bindings"]["model"] != read(reference / "plan.json")["bindings"]["model"]:
        raise ValueError("The registered chat panel requires the same base model and tokenizer")
    cfg.artifacts["trained"] = ExternalArtifact(**asdict(model))
    job = parent.with_name(parent.name + "-public-chat-v1")
    if job != reference:
        cfg.tracking.name_suffixes = [parent.name, "GSM8K + MATH-500", "Greedy chat"]
    plan = build_plan(cfg)
    if not job.exists():
        initialize(plan, cfg, job.name)
    if read(job / "plan.json")["fingerprint"] != plan.fingerprint:
        raise ValueError("Existing public evaluation has a different plan")
    if prepare_only:
        return job
    with (job / "public-grading.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = job / "public-results.json"
        if receipt.exists():
            saved = read(receipt)
            if (saved["checkpoint"], saved["run"], saved["plan"]) != (model.digest, target, plan.fingerprint):
                raise ValueError("Public evaluation receipt has different lineage")
            return saved
        evaluation = read(job / "ledger.json")
        if evaluation["status"] != "succeeded":
            evaluation = reconcile(job, retry_failed=True)
        if evaluation["status"] != "succeeded":
            raise RuntimeError(f"Public evaluation incomplete: {job}")
        dest = job / "public-final"
        dest.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=job) as tmp:
            panel, predictions = Path(tmp) / "panel", Path(tmp) / "predictions"
            materialize(ArtifactRef(**asdict(cfg.artifacts["benchmark"])), panel)
            materialize(output(evaluation, "decode", "predictions"), predictions)
            summary, rows = score_predictions(panel, predictions, model.digest)
        write_json(dest / "metrics.json", summary)
        write_bytes(dest / "scores.jsonl", b"".join(encoded(r)+b"\n" for r in rows))
        store = open_store(plan.artifact_root)
        for name in ("metrics.json", "scores.jsonl"):
            file = dest / name
            store.create_file(f"{job.name}/public-final-v1/{name}", file, file.stat().st_size, digest(file.read_bytes()))
        point = history.history_row("public_chat_final", entry["step"], model.digest, summary, PROMPTS)
        history.publish_run(target, parent.name, [point], parent / "tracking/eval-history")
        result = dict(run=target, plan=plan.fingerprint, checkpoint=model.digest, step=entry["step"], metrics=summary)
        write_json(receipt, result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--entity", required=True)
    p.add_argument("--publisher", type=Path, help="History publisher for older training release images")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("training", type=Path, nargs="+")
    args = p.parse_args()
    if args.publisher:
        spec = importlib.util.spec_from_file_location("history", args.publisher)
        history = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(history)
    else:
        from meftune.orchestration import eval_history as history
    for path in args.training:
        print(evaluate(path.resolve(), args.reference.resolve(), history, args.entity,
                       prepare_only=args.prepare_only), flush=True)


if __name__ == "__main__":
    main()
