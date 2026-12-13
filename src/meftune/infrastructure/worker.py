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
    if primary:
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
    context = StageContext(
        owner["run_id"],
        stage.id,
        attempt.name,
        str(attempt),
        owner["fence"],
        stage,
        tuple(request.get("required_outputs", [])),
        request.get("store_root"),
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
        result = capture_outputs(attempt, spec["outputs"], result)
        write_json(attempt / "result.json", result)


def main():
    attempt = Path(sys.argv[1])
    from contextlib import nullcontext

    with nullcontext() if sys.argv[2] == "--distributed" else os.fdopen(int(sys.argv[2]), "ab"):
        try:
            execute(attempt)
        except Exception as exc:  # noqa: BLE001 - persist the handler failure across the process boundary
            traceback.print_exc()
            write_json(attempt / "error.json", {"error": str(exc), "type": type(exc).__name__})
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
