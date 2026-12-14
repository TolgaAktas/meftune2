"""Run one frozen stage on an attached EC2 host in the pinned application runtime."""

import fcntl
import json
import os
import re
import subprocess
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from meftune.artifacts.checkpoints import controller_publisher
from meftune.artifacts.store import write_json
from meftune.infrastructure.local import RunError, boot_id, observe_worker


def metadata(key):
    """Read EC2 metadata with IMDSv2, bypassing application HTTP proxies."""
    client = build_opener(ProxyHandler({}))
    url = "http://169.254.169.254/latest/"
    token_request = Request(
        url + "api/token",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
    )
    with client.open(token_request, timeout=2) as response:
        token = response.read().decode()
    with client.open(
        Request(url + "meta-data/" + key, headers={"X-aws-ec2-metadata-token": token}),
        timeout=2,
    ) as response:
        return response.read().decode()


def local_flash_version(backend):
    from importlib.metadata import version
    from transformers.utils import is_flash_attn_3_available, is_flash_attn_4_available

    installed, package = {
        "flash_attention_3": (is_flash_attn_3_available, "flash-attn-3"),
        "flash_attention_4": (is_flash_attn_4_available, "flash-attn-4"),
    }[backend]
    if not installed():
        raise RunError(f"The pinned EC2 image is missing the local {backend} CUDA backend")
    return version(package)


def check_runtime(deploy, gpu_stage, attention_backend=None):
    runtime = os.environ.get("MEFTUNE_RUNTIME_ID", "")
    if (
        not re.fullmatch(r"sha256:[0-9a-f]{64}", runtime)
        or runtime != deploy["image_release"]
    ):
        raise RunError(
            "Start the controller in its pinned EC2 runtime and set MEFTUNE_RUNTIME_ID"
        )
    profile = deploy["ec2"]
    actual = metadata("instance-type")
    if actual != profile["instance_type"]:
        raise RunError(f"Expected {profile['instance_type']}, observed {actual}")
    observed = {
        "runtime": runtime,
        "instance_type": actual,
        "ami_id": metadata("ami-id"),
        "availability_zone": metadata("placement/availability-zone"),
    }
    if gpu_stage:
        import torch

        models = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        if len(models) != deploy["gpus_per_node"] or not all(
            profile["gpu_model"] in m for m in models
        ):
            raise RunError(
                f"GPU inventory does not match {profile['gpu_model']}: {models}"
            )
        observed.update(
            gpus=models, torch=str(torch.__version__), cuda=torch.version.cuda
        )
        if attention_backend in {"flash_attention_3", "flash_attention_4"}:
            observed["attention_package_version"] = local_flash_version(attention_backend)
        observed["attention_backend"] = attention_backend
    return observed


def stage_command(attempt, kind, gpu_count):
    args = [sys.executable, "-m"]
    if kind in {"sft", "infer"}:
        args += [
            "torch.distributed.run",
            "--standalone",
            "--local-addr=127.0.0.1",
            "--nnodes=1",
            f"--nproc-per-node={gpu_count}",
            "--max-restarts=0",
            "--module",
        ]
    return [*args, "meftune.infrastructure.worker", str(attempt), "--distributed"]


def observe_ec2(attempt, deploy):
    shared = Path(deploy["shared_root"]).resolve()
    if not attempt.is_relative_to(shared):
        raise RunError(f"Place run_root on the persistent volume under {shared}")
    request = json.loads((attempt / "request.json").read_bytes())
    sft = request["stage"]["kind"] == "sft"
    service = (
        controller_publisher(attempt, deploy["poll_seconds"]) if sft else nullcontext()
    )
    with service as publisher:
        for event in observe_worker(attempt, ec2=True):
            if publisher is not None and publisher.done():
                publisher.result()
            yield event


def supervise(attempt, claim_fd):
    request = json.loads((attempt / "request.json").read_bytes())
    deploy = request["ec2_deployment"]
    kind = request["stage"]["kind"]
    gpu = kind in {"sft", "infer"}
    boot = boot_id()
    receipt = attempt / "started.json"
    generation = 0
    if receipt.exists():
        previous = json.loads(receipt.read_bytes())
        if previous["boot_id"] == boot:
            raise RunError("An EC2 generation already started on this boot")
        generation = previous["generation"] + 1
    write_json(receipt, {"boot_id": boot, "generation": generation, "pid": os.getpid()})
    backend = request["stage"].get("settings", {}).get("attention_backend")
    observed = check_runtime(deploy, gpu, backend)
    work = attempt / "allocations" / str(generation)
    work.mkdir(exist_ok=True, parents=True)
    write_json(work / "hardware.json", observed)
    env = dict(os.environ, MEFTUNE_EC2_GENERATION=str(generation))
    lock = Path(deploy["shared_root"]) / ".meftune-gpus.lock"
    # The agent inherits both locks. Controller or supervisor loss cannot duplicate a live group.
    with lock.open("ab") if gpu else nullcontext() as devices:
        fds = [claim_fd]
        if devices is not None:
            fcntl.flock(devices, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds.append(devices.fileno())
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.Popen(
            stage_command(attempt, kind, deploy["gpus_per_node"]), env=env, pass_fds=fds
        )
        while True:
            try:
                status = proc.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                if kind == "sft" and not (work / "spot.json").exists():
                    try:
                        notice = metadata("spot/instance-action")
                    except (URLError, TimeoutError, OSError):
                        continue
                    write_json(work / "spot.json", {"notice": notice})
        if status:
            raise RunError(
                f"{kind} worker group exited with status {status}; see worker.log"
            )
    # Rank zero may finish before another rank fails. Only the supervisor commits the stage result.
    write_json(
        attempt / "result.json", json.loads((work / "worker-result.json").read_bytes())
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with os.fdopen(int(sys.argv[2]), "ab") as claim:
        try:
            supervise(folder, claim.fileno())
        except Exception as exc:  # noqa: BLE001 - persist any worker-group failure for the controller
            traceback.print_exc()
            write_json(
                folder / "error.json", {"error": str(exc), "type": type(exc).__name__}
            )
            sys.exit(1)
