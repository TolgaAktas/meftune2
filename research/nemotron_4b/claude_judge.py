"""Grade saved Qwen final sections with the pinned NeMo Skills math judge and Claude."""
import argparse
from collections import Counter
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

from meftune.artifacts.store import digest, encoded, write_bytes, write_json
from meftune.orchestration.eval_history import history_row, publish_run

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "run_artifacts/claude-judge"
RUNTIME = ARTIFACTS / "runtime/bin/python"
REVISION = "b123c1ac994f105a0624c099725229bfd1fd19d8"
ENDPOINT = "https://api.anthropic.com/v1/"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
FINAL_ANSWER_METRICS = ("accuracy_on_final_answers", "correct_final_answers", "final_answers", "final_answer_coverage")
VERDICT = re.compile(r"\s*Judge?ment:\s*(Yes|No)[.!]?\s*", re.IGNORECASE)


def load_panel(cfg, variant, limit):
    path = ROOT / cfg["predictions"]
    raw = path.read_bytes()
    if digest(raw) != cfg["predictions_sha256"]:
        raise ValueError(f"Predictions differ from the registered checkpoint export: {path}")
    panel = {}
    for line in raw.splitlines()[:limit]:
        item = json.loads(line)
        sample_id = item["sample_id"]
        if sample_id in panel:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        view = item[variant]
        answer = view["completion"].partition("</think>")[2].strip()
        if not item["reference"].strip() or not item["question"].strip():
            raise ValueError(f"Missing reference or question: {sample_id}")
        if view["finish_reason"] not in ("length", "stop"):
            raise ValueError(f"Unknown finish reason: {view['finish_reason']}")
        status = "judge"
        if not answer:
            status = "no_final_answer"
        elif answer == item["reference"].strip():
            status = "exact_match"
        panel[sample_id] = {
            "sample_id": sample_id, "problem": item["question"], "expected_answer": item["reference"],
            "predicted_answer": answer, "problem_id": item["problem_id"],
            "candidate_finish_reason": view["finish_reason"], "symbolic_grade": view["grade"],
            "route": status,
        }
    if not panel:
        raise ValueError("Empty prediction panel")
    return panel


def run_nemo(python, work, pending, model, max_tokens, concurrency, key, effort=None, *, endpoint=ENDPOINT):
    version_check = (
        "from importlib.metadata import distribution; import json; "
        "print(json.loads(distribution('nemo-skills').read_text('direct_url.json'))['vcs_info']['commit_id'])"
    )
    actual_revision = subprocess.check_output([str(python), "-c", version_check], text=True).strip()
    if actual_revision != REVISION:
        raise ValueError("NeMo Skills revision differs from the judge protocol. Rerun setup_claude_judge.sh.")
    work.mkdir()
    write_json(work / "settings.json", {"max_output_tokens": max_tokens, "model": model, "reasoning_effort": effort})
    fields = ("sample_id", "problem", "expected_answer", "predicted_answer")
    requests = [{k: row[k] for k in fields} for row in pending]
    write_bytes(work / "input.jsonl", b"".join(encoded(row) + b"\n" for row in requests))
    command = [
        str(python), "-m", "nemo_skills.inference.llm_math_judge",
        f"++input_file={json.dumps(str(work/'input.jsonl'))}",
        f"++output_file={json.dumps(str(work/'output.jsonl'))}",
        f"++server.server_type={'anthropic' if effort else 'openai'}", f"++server.base_url={endpoint}",
        f"++server.model={json.dumps(model)}", "++server.api_key_env_var=ANTHROPIC_API_KEY",
        "++inference.temperature=null", "++inference.top_p=null", "++inference.endpoint_type=chat",
        f"++inference.tokens_to_generate={max_tokens}", f"++max_concurrent_requests={concurrency}",
        "++add_generation_stats=true",
    ]
    env = {**os.environ, "ANTHROPIC_API_KEY": key or "", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    if effort:
        command += ["++server.model_class=claude_messages.ClaudeMessages", f"++server.effort={effort}"]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parent), env.get("PYTHONPATH"))))
    env.pop("OPENAI_CUSTOM_HEADERS", None)
    workspace_id = env.get("ANTHROPIC_WORKSPACE_ID")
    if workspace_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", workspace_id):
            raise ValueError("Invalid ANTHROPIC_WORKSPACE_ID")
        env["OPENAI_CUSTOM_HEADERS"] = f"anthropic-workspace-id: {workspace_id}"
    with (work / "nemo.log").open("a") as log:
        return subprocess.run(command, cwd=work, env=env, stdout=log, stderr=log).returncode


def collect(work, panel):
    # NeMo flushes each completed answer to -async before writing its ordered output.
    scores = {}
    protocol = work / "protocol.json"
    initial_cap = json.loads(protocol.read_bytes())["max_output_tokens"] if protocol.exists() else None
    for attempt in sorted(work.glob("attempt-*")):
        final = attempt / "output.jsonl"
        async_file = attempt / "output.jsonl-async"
        # The async file still exists if ordered output was interrupted during the final rewrite.
        source = async_file if async_file.exists() else final
        if not source.exists():
            continue
        settings = attempt / "settings.json"
        cap = json.loads(settings.read_bytes())["max_output_tokens"] if settings.exists() else initial_cap
        for line in source.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n") and source == async_file:
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            expected = panel[sid]
            for field in ("problem", "predicted_answer", "expected_answer"):
                if row[field] != expected[field]:
                    raise ValueError(f"Judged text disagrees with the source: {sid}")
            text = (row.get("judgement") or "").strip()
            match = VERDICT.fullmatch(text.splitlines()[-1].replace("**", "")) if text else None
            valid = bool(match) and row.get("finish_reason") in ("stop", None)
            if expected["route"] == "judge" and not row.get("finish_reason"):
                valid = False
            record = {**expected, "judgement": text, "judge_finish_reason": row.get("finish_reason"),
                      "correct": match[1].lower() == "yes" if valid else None,
                      "judge_max_output_tokens": cap if expected["route"] == "judge" else None,
                      "judge_input_tokens": row.get("num_input_tokens"),
                      "judge_output_tokens": row.get("num_generated_tokens")}
            if row.get("judge_response_model"):
                record["judge_response_model"] = row["judge_response_model"]
            scores[sid] = record
    return scores


def summarize(panel, scores):
    rows = []
    for sid, sample in panel.items():
        rows.append(scores.get(sid, {**sample, "correct": None, "judgement": None}))
    eligible = [r for r in rows if r["symbolic_grade"] != "invalid_reference"]
    answered = [r for r in rows if r["predicted_answer"]]
    resolved = sum(r["correct"] is not None for r in rows)
    summary = {
        "samples": len(rows), "judge_unresolved": len(rows) - resolved,
        "correct": sum(r["correct"] is True for r in rows),
        "final_answers": len(answered), "final_answer_coverage": len(answered) / len(rows),
        "no_final_answer": len(rows) - len(answered),
        "length_limited_with_final": sum(r["candidate_finish_reason"] == "length" and bool(r["predicted_answer"]) for r in rows),
        "exact_match": sum(r["route"] == "exact_match" for r in rows),
        "symbolic_eligible": len(eligible),
        "symbolic_correct": sum(r["symbolic_grade"] == "correct" for r in eligible),
    }
    if resolved == len(rows):
        correct_answered = sum(r["correct"] is True for r in answered)
        summary["correct_final_answers"] = correct_answered
        summary["accuracy_on_final_answers"] = correct_answered / len(answered) if answered else None
        summary["panel_accuracy"] = summary["correct"] / len(rows)
        if eligible:
            summary["accuracy_on_symbolic_eligible"] = sum(r["correct"] for r in eligible) / len(eligible)
    return rows, summary


def retry_hint(scores, retry_cap):
    caps = [r["judge_max_output_tokens"] for r in scores.values()
            if r["correct"] is None and r["judge_finish_reason"] == "length"
            and r["judge_max_output_tokens"]]
    if not caps:
        return "Inspect the latest NeMo log and rerun to retry unfinished verdicts."
    noun = "verdict" if len(caps) == 1 else "verdicts"
    retry = (f"Rerun to allow up to {retry_cap:,} output tokens on those rows."
             if retry_cap and retry_cap > max(caps)
             else "Inspect the saved verdict before retrying. Use --retry-capped-at TOKENS to override the limit.")
    return (f"Claude reached its output limit on {len(caps)} unfinished {noun}. "
            f"{retry} "
            "Add --prompt-for-key to enter a key at a hidden terminal prompt.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".yaml"))
    parser.add_argument("--variant", choices=["16k", "32k"], default="16k")
    parser.add_argument("--model", help="Claude model ID, overriding the panel config")
    parser.add_argument("--effort", choices=("default", *EFFORT_LEVELS),
                        help="Native Anthropic reasoning effort. 'default' replays the legacy provider protocol.")
    parser.add_argument("--limit", type=int, help="Judge the first N rows as a separate pilot")
    parser.add_argument("--dry-run", action="store_true", help="Read and count rows locally without contacting services")
    parser.add_argument("--prompt-for-key", action="store_true", help="Use a hidden terminal prompt in place of the environment key")
    parser.add_argument("--retry-capped-at", type=int, metavar="TOKENS",
                        help="Override the configured output token limit for previously length-limited judge verdicts")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_bytes())
    model = args.model or cfg["model"]
    effort = args.effort or cfg.get("reasoning_effort")
    if effort == "default":
        effort = None
    if effort is not None and effort not in EFFORT_LEVELS:
        parser.error("Unknown Anthropic reasoning_effort")
    initial_cap = cfg.get("reasoning_max_output_tokens", cfg["max_output_tokens"]) if effort else cfg["max_output_tokens"]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(cfg["concurrency"], initial_cap) < 1:
        parser.error("concurrency and max_output_tokens must be positive")
    retry_cap = args.retry_capped_at if args.retry_capped_at is not None else cfg.get("retry_capped_at")
    if retry_cap == initial_cap and args.retry_capped_at is None:
        retry_cap = None
    if retry_cap is not None and retry_cap <= initial_cap:
        parser.error("The retry cap must exceed the original output token limit")
    panel = load_panel(cfg, args.variant, args.limit)
    panel_id = digest(encoded(list(panel)))
    protocol = {"revision": REVISION, "prompt": "judge/math", "endpoint": ENDPOINT, "model": model,
                "variant": args.variant, "max_output_tokens": initial_cap,
                "policy": "after-first-think-close-v1", "panel": panel_id,
                "predictions_sha256": cfg["predictions_sha256"], "tracking": cfg["tracking"]}
    if effort:
        protocol.update(endpoint=ENDPOINT + "messages", reasoning_effort=effort)
    work = ARTIFACTS / (args.variant + "-" + digest(encoded(protocol))[:20])
    print(json.dumps({"samples": len(panel), "routes": dict(Counter(r["route"] for r in panel.values())),
                      "model": model, "reasoning_effort": effort, "max_output_tokens": initial_cap,
                      "workspace": str(work)}), flush=True)
    if args.dry_run:
        scores = collect(work, panel)
        _, summary = summarize(panel, scores)
        print(f"{summary['judge_unresolved']} of {len(panel)} rows still need a verdict.")
        if scores and summary["judge_unresolved"]:
            print(retry_hint(scores, retry_cap))
        return
    work.mkdir(exist_ok=True, parents=True)
    with (work / "judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(work / "protocol.json", protocol)
        scores = collect(work, panel)
        pending = [r for sid, r in panel.items() if scores.get(sid, {}).get("correct") is None]
        if pending:
            if not RUNTIME.is_file():
                parser.exit(1, "Install the CPU judge with bash research/nemotron_4b/setup_claude_judge.sh\n")
            key = None
            if any(r["route"] == "judge" for r in pending):
                if not args.prompt_for_key:
                    key = os.getenv("ANTHROPIC_API_KEY")
                if key:
                    print("Using ANTHROPIC_API_KEY from the environment. No key entry is needed.", flush=True)
                else:
                    if not sys.stdin.isatty():
                        parser.exit(1, "Open an interactive terminal for the hidden key prompt.\n")
                    key = getpass.getpass("Anthropic API key (hidden): ").strip()
                    if not key:
                        parser.exit(1, "No key entered.\n")
            batches = {}
            for sample in pending:
                cap = initial_cap
                previous = scores.get(sample["sample_id"], {})
                if retry_cap and previous.get("judge_finish_reason") == "length":
                    cap = retry_cap
                batches.setdefault(cap, []).append(sample)
            for cap, batch in batches.items():
                attempt = work / f"attempt-{len(list(work.glob('attempt-*'))) + 1:05d}"
                print(f"Processing {len(batch)} rows with a {cap}-token judge cap. NeMo log: {attempt/'nemo.log'}", flush=True)
                rc = run_nemo(RUNTIME, attempt, batch, model, cap, cfg["concurrency"], key, effort)
                if rc:
                    break
            scores = collect(work, panel)
        else:
            rc = 0
        rows, summary = summarize(panel, scores)
        extended = [row["judge_max_output_tokens"] for row in rows
                    if (row.get("judge_max_output_tokens") or 0) > initial_cap]
        if extended:
            summary.update(extended_cap_rows=len(extended), largest_judge_cap=max(extended))
        write_bytes(work / "scores.jsonl", b"".join(encoded(r) + b"\n" for r in rows))
        write_json(work / "summary.json", summary)
        print(json.dumps(summary), flush=True)
        if rc or summary["judge_unresolved"]:
            parser.exit(1, f"Incomplete judge output. {retry_hint(scores, retry_cap)}\n")
        accuracy = summary["accuracy_on_final_answers"]
        display = f"{accuracy:.2%}" if accuracy is not None else "undefined"
        print(f"Accuracy when a final answer was present: {display} "
              f"({summary['correct_final_answers']}/{summary['final_answers']}). "
              f"Final-answer coverage: {summary['final_answers']}/{summary['samples']} "
              f"({summary['final_answer_coverage']:.2%}).", flush=True)
        tracking = cfg["tracking"]
        os.environ["WANDB_BASE_URL"] = tracking["base_url"]
        stage = f"claude_judge_{args.variant}" + (f"_pilot_{len(panel)}" if args.limit else "")
        endpoint = {"source_id": "nemotron", "decoding_profile": f"{model}-{effort}" if effort else model}
        # Keep the historical panel metrics' point ID stable when backfilling saved verdicts.
        primary = {key: summary[key] for key in FINAL_ANSWER_METRICS}
        diagnostics = {key: value for key, value in summary.items() if key not in primary}
        points = [history_row(stage, tracking["step"], tracking["checkpoint"], [{**endpoint, **metrics}], panel_id)
                  for metrics in (primary, diagnostics)]
        publish_run(tracking["run"], tracking["group"], points, work / "tracking")
        print(f"Published checkpoint {tracking['step']} to {tracking['run']}", flush=True)


if __name__ == "__main__":
    main()
