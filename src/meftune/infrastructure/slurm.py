"""One Slurm allocation per stage and one torchrun agent per GPU host."""

import json
import re
import shlex
import subprocess
import time
from pathlib import Path

from meftune.artifacts.store import digest, write_json
from meftune.infrastructure.local import RunError


def command(argv):
    try:
        return subprocess.run(
            argv, check=True, text=True, capture_output=True
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise RunError(f"{argv[0]} failed: {exc.stderr.strip()}") from exc


def scripts(attempt, spec, deployment, release):
    resources = spec["resources"]
    gpu = spec["kind"] in ("sft", "infer")
    image = release["containers"]["gpu" if gpu else "cpu"]
    if not re.fullmatch(r"[\w./:-]+@sha256:[0-9a-f]{64}", image):
        raise RunError("Slurm requires a digest-addressed container")
    n = resources["nodes"]
    g = deployment["gpus_per_node"] if gpu else 0
    if min(n, g if gpu else 1) < 1:
        raise RunError("Invalid Slurm topology")
    shared = Path(deployment["shared_root"]).resolve()
    if not attempt.resolve().is_relative_to(shared):
        raise RunError("Place the run workspace on shared storage")
    cwd = Path(
        json.loads((attempt / "request.json").read_bytes()).get(
            "working_directory", shared
        )
    )
    if not cwd.is_relative_to(shared):
        raise RunError("Submit from the checkout on shared storage")
    mount = f"{shared}:{shared}"
    base = [
        "docker",
        "run",
        "--rm",
        "--network=host",
        "--ipc=host",
        "--volume",
        mount,
        "--workdir",
        str(cwd),
        "--env",
        "AWS_REGION",
        "--env",
        "WANDB_API_KEY",
        "--env",
        "SLURM_RESTART_COUNT",
        "--env",
        "SLURMD_NODENAME",
        "--env",
        f"HF_HOME={shared}/.hf",
        "--env",
        f"HOME={attempt}/home",
    ]
    host = attempt / "host.sh"
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "mkdir -p " + shlex.quote(str(attempt / "home")),
        "docker_args=( " + shlex.join(base) + ' --user "$(id -u):$(id -g)" )',
    ]
    if gpu:
        lines += [
            "docker_args+=( --gpus all --env MASTER_ADDR --env MASTER_PORT )",
            "if [[ -d /dev/infiniband ]]; then docker_args+=( --device=/dev/infiniband ); fi",
            'exec "${docker_args[@]}" '
            + shlex.quote(image)
            + f' torchrun --nnodes={n} --nproc-per-node={g} --node-rank="$SLURM_NODEID"'
            + ' --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" -m meftune.infrastructure.worker '
            + shlex.quote(str(attempt))
            + " --distributed",
        ]
    else:
        lines += [
            'exec "${docker_args[@]}" '
            + shlex.join(
                [
                    image,
                    "python",
                    "-m",
                    "meftune.infrastructure.worker",
                    str(attempt),
                    "--distributed",
                ]
            )
        ]
    host.write_text("\n".join(lines) + "\n")
    batch = attempt / "batch.sh"
    batch.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        + 'export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n "1p")\n'
        + "export MASTER_PORT=$((20000 + SLURM_JOB_ID % 30000))\n"
        + shlex.join(
            [
                "srun",
                "--kill-on-bad-exit=1",
                f"--nodes={n}",
                f"--ntasks={n}",
                "--ntasks-per-node=1",
                "bash",
                str(host),
            ]
        )
        + "\n"
    )
    name = "mf-" + digest(str(attempt).encode())[:20]
    args = [
        "sbatch",
        "--parsable",
        "--hold",
        "--requeue",
        "--job-name",
        name,
        "--partition",
        resources["queue"],
        "--nodes",
        str(n),
        "--ntasks-per-node",
        "1",
        "--output",
        str(attempt / "slurm-%j.log"),
    ]
    if gpu:
        args += ["--gpus-per-node", str(g)]
    return name, [*args, str(batch)]


def observe_slurm(attempt, deployment):
    request = json.loads((attempt / "request.json").read_bytes())
    release = json.loads(Path(deployment["image_release"]).read_bytes())
    name, argv = scripts(attempt, request["stage"], deployment, release)
    receipt = attempt / "slurm.json"
    if receipt.exists():
        job = json.loads(receipt.read_bytes())["job_id"]
    else:
        found = command(["squeue", "-h", "--name", name, "-o", "%A"]).split()
        if len(found) > 1:
            raise RunError("Multiple Slurm allocations claim this attempt")
        job = found[0] if found else command(argv).split(";")[0]
        if not job.isdigit():
            raise RunError("Invalid sbatch job ID")
        write_json(receipt, {"job_id": job, "job_name": name})
    if not (attempt / "released.json").exists():
        # A crash after release can leave a running or already-completed job.
        reason = (
            command(["squeue", "-h", "--jobs", job, "-o", "%r"])
            if not (attempt / "result.json").exists()
            else ""
        )
        if "JobHeldUser" in reason:
            command(["scontrol", "release", job])
        write_json(attempt / "released.json", {"job_id": job})
    yield "running", {"slurm_job_id": job}
    from contextlib import nullcontext

    from meftune.artifacts.checkpoints import controller_publisher

    publish = request["stage"]["kind"] == "sft"
    service = controller_publisher(attempt, deployment["poll_seconds"]) if publish else nullcontext()
    with service as publisher:
        yield from _watch(attempt, deployment, name, job, publisher)


def _watch(attempt, deployment, name, job, publisher):
    while True:
        if publisher is not None and publisher.done():
            publisher.result()
        for marker, state in [("result.json", "publishing"), ("error.json", "failed")]:
            if (attempt / marker).exists():
                yield state, json.loads((attempt / marker).read_bytes())
                return
        if url := deployment.get("spot_queue_url"):
            from meftune.infrastructure.interruptions import collect, respond

            inbox = Path(deployment["shared_root"]) / ".meftune-spot"
            collect(url, inbox)
            for allocation in sorted((attempt / "allocations").glob("*")):
                if allocation.name.isdigit():
                    respond(
                        attempt,
                        inbox,
                        job,
                        int(allocation.name),
                        command,
                        grace_seconds=deployment["warning_grace_seconds"],
                    )
        active = command(["squeue", "-h", "--name", name, "-o", "%A"]).split()
        if job not in active:
            if (attempt / "result.json").exists():
                continue
            from meftune.infrastructure.interruptions import recover_node_loss

            if recover_node_loss(
                attempt, job, deployment.get("node_failure_retries", 3), command
            ):
                time.sleep(deployment["poll_seconds"])
                continue
            epoch = attempt / "generation.json"
            failure = None
            if epoch.is_file():
                failure = (
                    attempt
                    / "allocations"
                    / str(json.loads(epoch.read_bytes()))
                    / "error.json"
                )
            detail = (
                json.loads(failure.read_bytes())
                if failure and failure.is_file()
                else {
                    "error": f"Slurm job {job} ended without a committed worker result"
                }
            )
            yield "failed", detail
            return
        time.sleep(deployment["poll_seconds"])
