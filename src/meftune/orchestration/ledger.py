"""Crash-safe local run initialization, plan integrity and attempt metadata."""

import hashlib
import json
import re
import sys
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf

from meftune.artifacts.store import digest, encoded, sync_dir, write_bytes, write_json
from meftune.infrastructure.local import RunError
from meftune.orchestration.contracts import STAGES
from meftune.orchestration.plan import public_settings


def workspace(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise RunError(f"Invalid run ID {run_id!r}")
    return Path(root).resolve() / run_id


def code_fingerprint():
    package = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        name = file.relative_to(package)
        # Config presets are frozen in the plan and installed in a separate directory in editable mode.
        if name.parts[0] not in {"configs", "vendor_trl"}:
            h.update(encoded([name.as_posix(), digest(file.read_bytes())]))
    from importlib.resources import files

    vendor = files("meftune.vendor_trl").joinpath("sft_trainer.py")
    h.update(encoded(["vendor_trl/sft_trainer.py", digest(vendor.read_bytes())]))
    return h.hexdigest()


def initialize(plan, config, run_id=None):
    run_id = run_id or uuid.uuid4().hex
    run = workspace(plan.run_root, run_id)
    deploy = plan.deployment
    if deploy and deploy["backend"] == "ec2_single":
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", deploy.get("image_release") or ""):
            raise RunError("EC2 execution requires the immutable runtime image ID")
        shared = Path(deploy["shared_root"])
        if not shared.is_absolute() or not run.is_relative_to(shared.resolve()):
            raise RunError(f"Place run_root on the persistent volume under {shared}")
    for stage in plan.stages:
        if STAGES[stage.kind].handler is None or (
            not plan.deployment
            and (
                stage.resources["nodes"] != 1
                or (
                    stage.resources["roles"] != {"cpu": 1}
                    and not (
                        (stage.kind == "sft" and stage.settings["sft_config"].get("use_cpu"))
                        or (stage.kind == "infer" and stage.settings.get("use_cpu"))
                    )
                )
            )
        ):
            raise RunError(
                f"{stage.id}: no local CPU execution backend for {stage.kind} on {stage.resources}"
            )
    run.parent.mkdir(parents=True, exist_ok=True)
    if run.exists():
        raise RunError(f"Run {run_id} already exists; resume it by ID")
    store_root = plan.artifact_root or str(run.parent)
    if not store_root.startswith("s3://"):
        store_root = str(Path(store_root).resolve())
    stages = [
        {"id": s.id, "path": f"{i:02d}_{s.id}", "attempts": [], "status": "pending"}
        for i, s in enumerate(plan.stages)
    ]
    with tempfile.TemporaryDirectory(dir=run.parent) as directory:
        staged = Path(directory) / "run"
        revision = code_fingerprint()
        resolved = OmegaConf.to_yaml(public_settings(asdict(config)))
        write_bytes(staged / "config" / "resolved.yaml", resolved.encode())
        write_json(
            staged / "lineage.json",
            {
                "run_id": run_id,
                "plan_fingerprint": plan.fingerprint,
                "code_fingerprint": revision,
                "python_version": sys.version.split()[0],
                "tracking": {**plan.tracking, "group": run_id},
            },
        )
        write_json(staged / "plan.json", asdict(plan))
        write_json(
            staged / "ledger.json",
            {
                "schema_version": 1,
                "run_id": run_id,
                "status": "pending",
                "plan_fingerprint": plan.fingerprint,
                "code_fingerprint": revision,
                "store_root": store_root,
                "stages": stages,
                "submission_directory": str(Path.cwd()),
            },
        )
        try:
            staged.rename(run)
        except OSError as exc:
            if run.exists():
                raise RunError(f"Run {run_id} already exists; resume it by ID") from exc
            raise
        sync_dir(run.parent)
    return run


def status(run):
    try:
        return json.loads((run / "ledger.json").read_bytes())
    except FileNotFoundError as exc:
        raise RunError(f"No run ledger at {run}") from exc


def read_plan(run, ledger):
    doc = json.loads((run / "plan.json").read_bytes())
    fingerprint = doc.pop("fingerprint")
    if doc.get("artifact_root") is None:
        doc.pop("artifact_root", None)  # C01 omits the default root when computing its fingerprint.
    if doc.get("deployment") is None:
        doc.pop("deployment", None)
    if fingerprint != ledger["plan_fingerprint"] or digest(encoded(doc)) != fingerprint:
        raise RunError(f"Frozen plan fingerprint mismatch for {run.name}")
    if ledger["code_fingerprint"] != code_fingerprint():
        raise RunError(f"Resume {run.name} with its recorded code revision")
    return doc
