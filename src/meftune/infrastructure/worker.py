"""Execute a frozen, single-stage request under the launcher's inherited attempt claim."""

import fcntl
import json
import os
import sys
import traceback
from pathlib import Path

from hydra.utils import get_class

from meftune.artifacts.manifest import ArtifactRef, capture_outputs, materialize
from meftune.artifacts.models import cache_model_artifact
from meftune.artifacts.store import write_json
from meftune.configuration.compose import typed
from meftune.orchestration.contracts import (
    STAGES,
    ArtifactInput,
    StageContext,
    StageInputs,
)


def execute(attempt: Path):
    request = json.loads((attempt / "request.json").read_bytes())
    primary = int(os.environ.get("RANK", "0")) == 0
    ec2 = "ec2_deployment" in request
    if primary and not ec2:
        write_json(attempt / "started.json", {"pid": os.getpid(), "attempt_id": attempt.name})
    owner = request["producer"]
    spec = request["stage"]
    contract = STAGES[spec["kind"]]
    stage = typed(
        contract.schema,
        {
            "id": spec["id"],
            "kind": spec["kind"],
            "inputs": spec["inputs"],
            "outputs": list(spec["outputs"]),
            "resources": spec["resources"],
            **spec["settings"],
        },
        spec["id"],
    )
    allocated = "--distributed" in sys.argv and spec["kind"] in ("sft", "infer")
    generation = int(os.environ.get("MEFTUNE_EC2_GENERATION" if ec2 else "SLURM_RESTART_COUNT", "0"))
    work = attempt / "allocations" / str(generation) if allocated or ec2 else attempt
    work.mkdir(exist_ok=True, parents=True)
    if allocated:
        with (attempt / "epoch.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            epoch = attempt / "generation.json"
            previous = json.loads(epoch.read_bytes()) if epoch.exists() else -1
            if previous > generation:
                raise RuntimeError("Obsolete Slurm generation")
            if previous < generation:
                write_json(epoch, generation)
    recovery = None
    if allocated and spec["kind"] == "sft":
        from meftune.infrastructure.interruptions import (
            recovery_checkpoint,
            register_host,
        )

        if request.get("spot_queue_url"):
            register_host(work)
        if generation:
            recovery = recovery_checkpoint(attempt, generation, controller_owned=True)
    context = StageContext(
        owner["run_id"],
        stage.id,
        f"{attempt.name}-r{generation}" if allocated else attempt.name,
        str(work),
        owner["fence"],
        stage,
        tuple(request.get("required_outputs", [])),
        request.get("store_root"),
        str(attempt) if allocated or ec2 else None,
        recovery,
        ec2 or bool(request.get("spot_queue_url")),
        request.get("ec2_deployment"),
        request.get("tracking_labels"),
    )
    inputs = StageInputs(request["bindings"], {})
    for port, entries in request["artifacts"].items():
        inputs.artifacts[port] = []
        for i, record in enumerate(entries):
            ref = ArtifactRef(**record)
            destination = attempt / "inputs" / port / str(i)
            if ref.kind == "model":
                destination, _ = cache_model_artifact(
                    ref,
                    Path(request["model_cache"]),
                    tokenizer_only=stage.kind in {"curate", "prepare_sft"},
                )
            else:
                destination.parent.mkdir(exist_ok=True, parents=True)
                with destination.with_suffix(".lock").open("ab") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not destination.exists():
                        materialize(ref, destination)
            inputs.artifacts[port].append(
                ArtifactInput(ref.kind, ref.manifest, ref.digest, str(destination))
            )
    handler = get_class(contract.handler)()
    result = handler.run(context, inputs)
    if primary:
        if ec2 and stage.kind in {"sft", "infer"}:
            output = "metrics" if stage.kind == "sft" else "predictions"
            write_json(work / output / "hardware.json", json.loads((work / "hardware.json").read_bytes()))
        result = capture_outputs(work, spec["outputs"], result)
        if allocated or ec2:
            for descriptor in result["outputs"].values():
                if "directory" in descriptor:
                    descriptor["directory"] = (
                        work.relative_to(attempt) / descriptor["directory"]
                    ).as_posix()
        with (attempt / "epoch.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not allocated or json.loads((attempt / "generation.json").read_bytes()) == generation:
                write_json(work / "worker-result.json" if ec2 else attempt / "result.json", result)


def main():
    attempt = Path(sys.argv[1])
    from contextlib import nullcontext

    with nullcontext() if sys.argv[2] == "--distributed" else os.fdopen(int(sys.argv[2]), "ab"):
        try:
            execute(attempt)
        except Exception as exc:  # noqa: BLE001 - persist the handler failure across the process boundary
            traceback.print_exc()
            directory = attempt
            if sys.argv[2] == "--distributed" and (attempt / "generation.json").exists():
                directory = attempt / "allocations" / os.environ.get("MEFTUNE_EC2_GENERATION", os.environ.get("SLURM_RESTART_COUNT", "0"))
            name = f"rank-{os.environ.get('RANK', '0')}-error.json" if "MEFTUNE_EC2_GENERATION" in os.environ else "error.json"
            write_json(directory / name, {"error": str(exc), "type": type(exc).__name__})
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
