"""Use an inherited POSIX lock as the durable local launcher's single-execution claim."""

import fcntl
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class RunError(ValueError):
    pass


@contextmanager
def exclusive(path: Path):
    with path.open("a+b") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunError(f"Active controller owns {path.parent}") from exc
        yield


def _poll_or_launch(attempt: Path, process=None):
    """Return (state, child, detail). The kernel releases a dead worker's lock automatically."""
    if process is not None:
        process.poll()  # Reap a child owned by this controller.
    with (attempt / "worker.lock").open("a+b") as claim:
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "running", process, None
        for marker, state in (("result.json", "publishing"), ("error.json", "failed")):
            if (attempt / marker).exists():
                return state, process, json.loads((attempt / marker).read_bytes())
        if (attempt / "started.json").exists() or process is not None:
            return "failed", process, {"error": "worker exited without a closed result; see worker.log"}
        with (attempt / "worker.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "meftune.infrastructure.worker", str(attempt), str(claim.fileno())],
                stdin=subprocess.DEVNULL,
                cwd=json.loads((attempt / "request.json").read_bytes()).get("working_directory"),
                stdout=log,
                stderr=log,
                pass_fds=(claim.fileno(),),
                start_new_session=True,
            )
        return "running", process, None


def observe_worker(attempt: Path):
    """Yield PID updates on launch or reattachment, then the worker's terminal result."""
    process = None
    reported_pid = None
    while True:
        state, process, detail = _poll_or_launch(attempt, process)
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
