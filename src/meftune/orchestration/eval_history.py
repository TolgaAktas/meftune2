"""Publish scored checkpoints to the history of their originating W&B training runs."""

import argparse
import fcntl
import inspect
import json
import os
import re
from pathlib import Path, PurePosixPath
from time import sleep
from urllib.parse import quote

from meftune.artifacts.store import digest, encoded, write_json
from meftune.studies.optimize import read_output

AXIS = "eval/checkpoint_step"
POINT = "eval/point_id"


def history_row(stage, step, checkpoint, endpoints, panel):
    values = {AXIS: step, "eval/checkpoint_id": checkpoint, "eval/scoring_stage": stage}
    if panel:
        values["eval/panel_digest"] = panel
    for endpoint in endpoints:
        prefix = "/".join(("eval", stage, quote(endpoint["source_id"], safe=""),
                           quote(endpoint["decoding_profile"], safe="")))
        for key, value in endpoint.items():
            if isinstance(value, (int, float)):
                values[f"{prefix}/{quote(key, safe='')}"] = value
        for status, count in endpoint.get("statuses", {}).items():
            values[f"{prefix}/status/{quote(status, safe='')}"] = count
    values[POINT] = digest(encoded(values))
    return values


def training_destination(workspace, ledger, fit, checkpoint, entity):
    step = checkpoint["step"]
    parts = PurePosixPath(checkpoint["model"]["manifest"]).parts
    group = ledger["run_id"]
    if (len(parts) < 7 or parts[-7:-4] != (group, fit["id"], "checkpoints")
            or parts[-3:] != (f"{step:012d}", "hf", "artifact.json")):
        raise ValueError("Checkpoint address differs from the training stage and step")
    attempt = parts[-4]
    record = next(s for s in ledger["stages"] if s["id"] == fit["id"])
    for origin in record["attempts"]:
        match = re.fullmatch(re.escape(origin["attempt_id"]) + r"(?:-r(\d+))?", attempt)
        if match:
            break
    else:
        raise ValueError("Checkpoint attempt is absent from the training ledger")
    root = workspace / record["path"] / "attempts" / origin["attempt_id"]
    if match[1] is not None:
        root = root / "allocations" / match[1]
    run_id = f"{group}-{fit['id']}-{attempt}"
    receipt = root / "tracking" / "identity.json"
    if receipt.exists():
        identity = json.loads(receipt.read_bytes())
        if (identity["id"] != run_id or identity["group"] != group
                or identity["project"] != fit["settings"]["tracking_project"]):
            raise ValueError("W&B identity differs from the checkpoint producer")
        entity = identity.get("entity") or entity
    if not entity:
        raise ValueError("Supply --entity for a training run without a recorded W&B entity")
    return f"{entity}/{fit['settings']['tracking_project']}/{run_id}"


def publish_run(path, group, rows, directory):
    import wandb

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "eval-history.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def observed(wanted):
            remote = wandb.Api(timeout=30).run(path)
            if remote.group != group or remote.job_type != "sft" or list(remote.path) != path.split("/"):
                raise ValueError("Refusing to write outside the recorded SFT run")
            # Sampled history can expose a recent upload before the full scan has caught up.
            seen = {row.get(POINT) for row in remote.history(keys=[POINT], pandas=False)}
            if not wanted <= seen:
                # Older W&B clients scan directly and have no local history-cache option.
                options = {"use_cache": False} if "use_cache" in inspect.signature(remote.scan_history).parameters else {}
                seen.update(row.get(POINT) for row in remote.scan_history(keys=[POINT], **options))
            # A resumed run may index the endpoint's numeric series before its shared point-ID series.
            missing = wanted - seen
            series = set()
            for row in rows:
                if row[POINT] in missing:
                    metric = next((k for k, v in row.items() if k != AXIS and isinstance(v, (int, float))), None)
                    if metric:
                        series.add(metric)
            for metric in series:
                seen.update(row.get(POINT) for row in remote.history(keys=[metric, POINT], pandas=False))
                if wanted <= seen:
                    break
            return seen

        existing = observed({r[POINT] for r in rows})
        pending = [r for r in sorted(rows, key=lambda r: r[AXIS]) if r[POINT] not in existing]
        if not pending:
            return
        entity, project, run_id = path.split("/")
        with wandb.init(entity=entity, project=project, id=run_id, resume="must", mode="online",
                        dir=str(directory), settings=wandb.Settings(x_disable_stats=True, init_timeout=30)) as run:
            run.define_metric(AXIS)
            run.define_metric("eval/*", step_metric=AXIS)
            for row in pending:
                # W&B appends after training history. The custom axis carries the original optimizer step.
                run.log(row)
        expected = {r[POINT] for r in pending}
        for delay in (0, 2, 4, 8, 16, 30):
            if delay:
                sleep(delay)
            missing = expected - observed(expected)
            if not missing:
                return
        raise RuntimeError(f"W&B sync finished for {path}. History readback is still pending for "
                           f"{', '.join(sorted(missing))}. Retry publication from the saved evaluation.")


def publish_evaluation(workspace, stage, training_workspaces=(), entity=None):
    workspace = Path(workspace)
    ledger = json.loads((workspace / "ledger.json").read_bytes())
    plan = json.loads((workspace / "plan.json").read_bytes())
    if not plan["tracking"].get("enabled", True) or os.environ.get("WANDB_MODE") == "disabled":
        return {}
    if os.environ.get("WANDB_MODE") in ("offline", "dryrun"):
        raise ValueError("W&B history publication requires online mode")
    score = next(s for s in ledger["stages"] if s["id"] == stage)
    if score["status"] != "succeeded":
        raise ValueError("Evaluation must be committed before publishing to W&B")
    scores = read_output(ledger, stage, "metrics", "metrics.json")
    endpoints = {}
    for row in scores["endpoints"]:
        endpoints.setdefault(row["checkpoint_id"], []).append(row)
    posted = {}
    submission = Path(ledger.get("submission_directory", Path.cwd()))
    configured = [submission / Path(p).expanduser() for p in plan["tracking"].get("evaluation_training_workspaces", [])]
    origins = [workspace, *configured, *training_workspaces]
    for origin in dict.fromkeys(Path(p).resolve() for p in origins):
        training = json.loads((origin / "plan.json").read_bytes())
        source = json.loads((origin / "ledger.json").read_bytes())
        completed = {s["id"] for s in source["stages"] if s["status"] == "succeeded"}
        for fit in training["stages"]:
            if fit["kind"] != "sft" or fit["id"] not in completed or not fit["settings"].get("wandb_enabled", True):
                continue
            index = read_output(source, fit["id"], "checkpoint_index", "index.json")
            runs = {}
            for entry in index["checkpoints"]:
                checkpoint = entry.get("model", {}).get("digest")
                if checkpoint not in endpoints:
                    continue
                target = training_destination(origin, source, fit, entry, entity)
                point = history_row(stage, entry["step"], checkpoint, endpoints[checkpoint], scores.get("prompt_digest"))
                runs.setdefault(target, []).append(point)
            for target, rows in runs.items():
                publish_run(target, source["run_id"], rows, origin / "tracking" / "eval-history")
                posted[target] = sorted(r[AXIS] for r in rows)
    if len(origins) > 1 and endpoints and not posted:
        raise ValueError("No scored checkpoint belongs to the declared training workspaces")
    write_json(workspace / "tracking" / f"eval-history-{stage}.json", posted)
    return posted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--training-workspace", type=Path, action="append", default=[])
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    args = parser.parse_args()
    print(json.dumps(publish_evaluation(args.workspace, args.stage, args.training_workspace, args.entity)))
