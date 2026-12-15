"""Single-owner local stage orchestration. Workers write results; the controller publishes them."""

import json
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.publisher import StagePublisher
from meftune.artifacts.store import (
    ArtifactError,
    digest,
    encoded,
    open_store,
    write_json,
)
from meftune.infrastructure.local import RunError, exclusive, observe_worker
from meftune.orchestration.ledger import read_plan, status
from meftune.orchestration.tracking import pipeline_run, stage_summary


def worker_request(plan, ledger, spec, attempt_id):
    bindings, artifacts, input_digests = {}, {}, {}
    producers = {stage["id"]: stage for stage in ledger["stages"]}
    for port, value in spec["inputs"].items():
        input_digests[port] = []
        for uri in value if isinstance(value, list) else [value]:
            if uri.startswith("config://"):
                name = uri.removeprefix("config://")
                config = plan["bindings"][name]
                if not name.startswith("artifacts."):
                    if config["kind"] == "model":
                        settings = config["settings"]
                        source = settings["source"]
                        local = Path(ledger["submission_directory"]) / Path(source).expanduser()
                        if not source.startswith("s3://") and (
                            source.startswith((".", "~")) or local.exists()
                        ):
                            config = {
                                **config,
                                "settings": {**settings, "source": str(local)},
                            }
                    bindings.setdefault(port, []).append(config)
                    input_digests[port].append(digest(encoded(config)))
                    continue
                settings = dict(config["settings"])
                if not settings["manifest"].startswith("s3://"):
                    settings["manifest"] = str(Path(ledger["submission_directory"]) / settings["manifest"])
                ref = ArtifactRef(**settings)
            else:
                producer, key = uri.removeprefix("stage://").split("/", 1)
                _, manifest = load_ref(ArtifactRef(**producers[producer]["manifest"]))
                ref = ArtifactRef(**manifest["outputs"][key])
            artifacts.setdefault(port, []).append(asdict(ref))
            input_digests[port].append(ref.digest)
    request = {
        "producer": {
            "run_id": ledger["run_id"],
            "stage_id": spec["id"],
            "attempt_id": attempt_id,
            "fence": attempt_id,
            "plan_fingerprint": ledger["plan_fingerprint"],
            "code_fingerprint": ledger["code_fingerprint"],
            "input_digests": input_digests,
        },
        **({"store_root": ledger["store_root"]} if spec["kind"] == "sft" else {}),
        "stage": spec,
        "bindings": bindings,
        "artifacts": artifacts,
    }
    if spec["kind"] == "sft":
        tracking = plan.get("tracking", {})
        labels = {k: tracking[k] for k in ("name_prefix", "name_suffixes", "tags") if tracking.get(k)}
        if labels:
            request["tracking_labels"] = labels
    if any(ref["kind"] == "model" for refs in artifacts.values() for ref in refs):
        root = Path(ledger["submission_directory"]) / plan["run_root"]
        request["model_cache"] = str(root / ".cache" / "models")
    if spec["kind"] == "curate":
        prefix = f"stage://{spec['id']}/"
        request["required_outputs"] = sorted(
            {
                uri.removeprefix(prefix)
                for consumer in plan["stages"]
                for value in consumer["inputs"].values()
                for uri in (value if isinstance(value, list) else [value])
                if uri.startswith(prefix)
            }
        )
        request["working_directory"] = ledger["submission_directory"]
    if deploy := plan.get("deployment"):
        if deploy["backend"] == "ec2_single":
            request["ec2_deployment"] = deploy
        if deploy.get("spot_queue_url"):
            request["spot_queue_url"] = deploy["spot_queue_url"]
        request["working_directory"] = ledger["submission_directory"]
    return request


def _drive_stage(run, plan, ledger, spec, record, store, retry):
    publisher = StagePublisher(store, f"{run.name}/{record['path']}")
    history = record["attempts"]
    if record["status"] == "succeeded":
        load_ref(ArtifactRef(**record["manifest"]))
        return

    def save(state):
        record["status"] = state
        history[-1]["status"] = state
        write_json(run / "ledger.json", ledger)

    while True:
        if not history or record["status"] == "failed":
            if history and not retry:
                raise RunError(history[-1]["error"])
            previous = history[-1]["attempt_id"] if history else None
            attempt_id = uuid.uuid4().hex
            history.append(
                {
                    "attempt_id": attempt_id,
                    "previous_fence": previous,
                    "job_key": f"{run.name}/{spec['id']}/{attempt_id}",
                }
            )
            save("submitted")
            retry = False
        attempt_record = history[-1]
        fence = attempt_record["attempt_id"]
        attempt = run / record["path"] / "attempts" / fence
        attempt.mkdir(parents=True, exist_ok=True)
        publisher.begin(fence, attempt_record["previous_fence"])
        ref = publisher.recover(fence)
        if ref is None:
            request_path = attempt / "request.json"
            request = worker_request(plan, ledger, spec, fence)
            if request_path.exists():
                if json.loads(request_path.read_bytes()) != request:
                    raise RunError(f"{attempt}: frozen worker request changed")
            else:
                write_json(request_path, request)
            deploy = plan.get("deployment")
            if deploy and deploy["backend"] == "ec2_single":
                from meftune.infrastructure.ec2_single import observe_ec2

                events = observe_ec2(attempt, deploy)
            elif deploy:
                from meftune.infrastructure.slurm import observe_slurm

                events = observe_slurm(attempt, deploy)
            else:
                events = observe_worker(attempt)
            for state, detail in events:
                if state == "publishing":
                    save("publishing")
                    try:
                        ref = publisher.publish(request["producer"], attempt, spec["outputs"], detail)
                    except ArtifactError as exc:
                        # A broken closed inventory needs a new attempt. An I/O interruption can retry it.
                        attempt_record["error"] = str(exc)
                        save("failed")
                else:
                    attempt_record.update(detail)
                    save(state)
        if ref is not None:
            record["manifest"] = asdict(ref)
            save("succeeded")
            return


def reconcile(run, *, retry_failed):
    with exclusive(run / "controller.lock"), ExitStack() as resources:
        ledger = status(run)
        plan = read_plan(run, ledger)
        store = open_store(ledger["store_root"])
        ledger["status"] = "running"
        ledger.pop("error", None)
        write_json(run / "ledger.json", ledger)
        tracking = resources.enter_context(pipeline_run(run, plan, ledger))
        for spec, record in zip(plan["stages"], ledger["stages"], strict=True):
            try:
                if tracking is not None:
                    tracking("stage", spec["id"])
                _drive_stage(run, plan, ledger, spec, record, store, retry_failed)
            except Exception as exc:
                # A closed result in "publishing" remains eligible for publication on resume.
                ledger.update(status="failed", error=f"{ledger['run_id']}/{spec['id']}: {exc}")
                write_json(run / "ledger.json", ledger)
                raise RunError(ledger["error"]) from exc
            finally:
                if tracking is not None:
                    tracking("stage/" + spec["id"], stage_summary(record, run))
        ledger["status"] = "succeeded"
        from meftune.artifacts.tuning_weights import release_evaluated_weights

        release_evaluated_weights(run, plan, ledger)
        write_json(run / "ledger.json", ledger)
        return ledger
