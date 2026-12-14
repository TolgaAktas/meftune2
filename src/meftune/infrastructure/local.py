"""Use an inherited POSIX lock as the durable local launcher's single-execution claim."""

import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class RunError(ValueError):
    pass


def require_controller():
    if "RANK" in os.environ and os.environ.get("WORLD_SIZE", "1") != "1":
        raise RunError("Run the meftune controller once outside torchrun")


@contextmanager
def exclusive(path: Path):
    with path.open("a+b") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunError(f"Active controller owns {path.parent}") from exc
        yield


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _poll_or_launch(attempt: Path, process=None, *, ec2=False):
    """Return (state, child, detail). The kernel releases a dead worker's lock automatically."""
    if process is not None:
        process.poll()  # Reap a child owned by this controller.
    with (attempt / "worker.lock").open("a+b") as claim:
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "running", process, None
        result = attempt / "result.json"
        if result.exists():
            return "publishing", process, json.loads(result.read_bytes())

        started = attempt / "started.json"
        replaced = False
        if ec2 and started.exists():
            receipt = json.loads(started.read_bytes())
            deploy = json.loads((attempt / "request.json").read_bytes())["ec2_deployment"]
            replaced = (receipt["boot_id"] != boot_id()
                        and receipt["generation"] < deploy["node_failure_retries"])
        error = attempt / "error.json"
        if error.exists():
            if not replaced:
                return "failed", process, json.loads(error.read_bytes())
            previous = attempt / "allocations" / str(receipt["generation"])
            previous.mkdir(parents=True, exist_ok=True)
            error.replace(previous / "supervisor-error.json")
        if (started.exists() and not replaced) or process is not None:
            return "failed", process, {"error": "worker exited without a closed result; see worker.log"}
        with (attempt / "worker.log").open("ab") as log:
            module = "ec2_single" if ec2 else "worker"
            process = subprocess.Popen(
                [sys.executable, "-m", f"meftune.infrastructure.{module}", str(attempt), str(claim.fileno())],
                stdin=subprocess.DEVNULL,
                cwd=json.loads((attempt / "request.json").read_bytes()).get("working_directory"),
                stdout=log,
                stderr=log,
                pass_fds=(claim.fileno(),),
                start_new_session=True,
            )
        return "running", process, None


def observe_worker(attempt: Path, *, ec2=False):
    """Yield PID updates on launch or reattachment, then the worker's terminal result."""
    process = None
    reported_pid = None
    while True:
        state, process, detail = _poll_or_launch(attempt, process, ec2=ec2)
        if state != "running":
            if process is not None:
                process.wait()
            yield state, detail
            return
        pid = process.pid if process else reported_pid
        if pid is None and (attempt / "started.json").exists():
            pid = json.loads((attempt / "started.json").read_bytes())["pid"]
        if pid is not None and pid != reported_pid:
            yield state, {"pid": pid}
            reported_pid = pid
        time.sleep(0.05)
