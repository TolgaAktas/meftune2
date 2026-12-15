"""W&B experiment records owned by the single pipeline controller."""

import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import time

from meftune.artifacts.store import write_json
from meftune.orchestration.run_labels import pipeline_labels

HEARTBEAT_SECONDS = 60


def open_run(directory, *, system_metrics=True, **identity):
    import wandb

    directory.mkdir(parents=True, exist_ok=True)
    options = dict(
        dir=str(directory),
        settings=wandb.Settings(init_timeout=15, x_disable_stats=not system_metrics),
        **identity,
    )
    try:
        run = wandb.init(resume="allow", **options)
    except Exception:
        # Keep a syncable SDK journal when authentication or the network is unavailable.
        run = wandb.init(mode="offline", **options)
    if run.offline:
        write_json(
            directory / "wandb-offline.json",
            {
                "id": run.id,
                "sync_directory": str(Path(run.dir).parent),
            },
        )
    return run


def stage_summary(stage, workspace):
    """Read aggregate metrics from closed stage outputs and leave item-level data in the store."""
    result = {"status": stage["status"], "attempts": len(stage["attempts"])}
    if "manifest" in stage:
        result["manifest"] = stage["manifest"]["manifest"]
    if stage["status"] != "succeeded" or not stage["attempts"]:
        return result
    attempt = (
        workspace / stage["path"] / "attempts" / stage["attempts"][-1]["attempt_id"]
    )
    receipt = attempt / "result.json"
    if not receipt.is_file():
        return result
    closed = json.loads(receipt.read_bytes())
    result["counters"] = closed.get("counters", {})
    output = closed.get("outputs", {}).get("metrics", {})
    if "directory" in output:
        metrics = attempt / output["directory"] / "metrics.json"
        if metrics.is_file():
            values = json.loads(metrics.read_bytes())
            result["metrics"] = {
                key: value
                for key, value in values.items()
                if isinstance(value, (int, float))
                or key in ("endpoints", "convergence")
            }
    return result


@contextmanager
def pipeline_run(workspace, plan, ledger):
    if (
        not plan["tracking"].get("enabled", True)
        or os.environ.get("WANDB_MODE") == "disabled"
    ):
        yield None
        return
    directory = workspace / "tracking"
    run_id = ledger["run_id"]
    run = open_run(
        directory,
        system_metrics=False,
        project=plan["tracking"]["project"],
        id="pipeline-" + run_id,
        **pipeline_labels(plan),
        group=run_id,
        job_type="pipeline",
        config={
            "plan_fingerprint": ledger["plan_fingerprint"],
            "code_fingerprint": ledger["code_fingerprint"],
            "stages": [{"id": s["id"], "kind": s["kind"]} for s in plan["stages"]],
        },
    )
    summary = {}
    score_stages = {s["id"] for s in plan["stages"] if s["kind"] == "evaluate"}
    has_training = any(s["kind"] == "sft" for s in plan["stages"]) or plan["tracking"].get("evaluation_training_workspaces")

    def update(key, value):
        summary[key] = value
        write_json(directory / "summary.json", summary)
        try:
            run.summary.update(summary)
        except Exception as exc:
            # The next update replays the entire current summary after a transient outage.
            write_json(directory / "wandb-pending.json", {"error": type(exc).__name__})
        else:
            (directory / "wandb-pending.json").unlink(missing_ok=True)
        stage = key.removeprefix("stage/")
        if has_training and stage in score_stages and isinstance(value, dict) and value.get("status") == "succeeded":
            pending = directory / f"eval-history-{stage}-pending.json"
            command = [sys.executable, "-m", "meftune.orchestration.eval_history", str(workspace), "--stage", stage]
            if isinstance(run.entity, str) and run.entity:
                command += ["--entity", run.entity]
            # The active pipeline SDK session and the resumed training session need separate processes.
            if run.offline:
                write_json(pending, {"reason": "offline", "command": command})
            else:
                log = directory / f"eval-history-{stage}.log"
                with log.open("ab") as stream:
                    sent = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if sent.returncode:
                    write_json(pending, {"returncode": sent.returncode, "command": command})
                    logging.getLogger(__name__).warning("W&B evaluation history pending; see %s", log)
                else:
                    pending.unlink(missing_ok=True)

    # Long GPU stages can leave the CPU controller's summary unchanged for hours.
    # The backend needs file-stream activity to distinguish that from a dead run.
    stopped = Event()

    def heartbeat():
        while not stopped.is_set():
            try:
                run.log({"pipeline/heartbeat_unix_s": time()})
            except Exception as exc:
                logging.getLogger(__name__).warning("Pipeline heartbeat failed: %s", type(exc).__name__)
            if stopped.wait(HEARTBEAT_SECONDS):
                break

    thread = Thread(target=heartbeat, name="pipeline-wandb-heartbeat", daemon=True)
    thread.start()
    try:
        update("status", "running")
        yield update
    finally:
        stopped.set()
        thread.join()
        update("status", ledger["status"])
        try:
            run.finish(exit_code=0 if ledger["status"] == "succeeded" else 1)
        except Exception as exc:
            write_json(directory / "wandb-pending.json", {"error": type(exc).__name__})
