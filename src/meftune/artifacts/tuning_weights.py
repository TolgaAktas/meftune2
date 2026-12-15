"""Keep a sweep's final weights on the shared filesystem only until decoding succeeds."""
from dataclasses import asdict
from pathlib import Path
import shutil

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.models import local_inventory, verify_portable
from meftune.artifacts.store import digest, encoded, write_json


def export_for_evaluation(trainer, tokenizer, source, workspace, context, owner, step):
    dest = (workspace / "eval_handoff" / context.run_id / context.stage_id / "checkpoints" /
            context.attempt_id / f"{step:012d}" / "hf")
    files = dest / "files"
    if trainer.is_world_process_zero():
        files.mkdir(parents=True)
        # ZeRO-2 replicates the model. Save the HF weights without optimizer or scheduler state.
        trainer.accelerator.unwrap_model(trainer.model).save_pretrained(files, safe_serialization=True)
        tokenizer.save_pretrained(files)
        for p in source.glob("*processor_config.json"):
            shutil.copyfile(p, files / p.name)
        verify_portable(files, tokenizer_only=False)
        doc = {"kind": "model", "schema_version": 1, "producer": owner, "files": local_inventory(files, False),
               "retention": "until_evaluation"}
        write_json(dest / "artifact.json", doc)
        ref = ArtifactRef("model", str(dest / "artifact.json"), digest(encoded(doc)))
        return {"step": step, "final": True, "model": asdict(ref)}


def release_evaluated_weights(run, plan, ledger, *, public_checkpoint=None):
    if ledger["status"] != "succeeded":
        return
    for spec in plan["stages"]:
        if spec["kind"] != "sft" or not spec["settings"]["checkpoints"].get("final_eval_only"):
            continue
        if spec["settings"]["checkpoints"].get("public_reference") and public_checkpoint is None:
            continue
        record = next(s for s in ledger["stages"] if s["id"] == spec["id"])
        _, stage = load_ref(ArtifactRef(**record["manifest"]))
        ref = ArtifactRef(**stage["outputs"]["final_model"])
        if public_checkpoint is not None and public_checkpoint != ref.digest:
            raise ValueError("Public scores belong to another checkpoint")
        _, doc = load_ref(ref)
        attempt = record["attempts"][-1]["attempt_id"]
        workspace = (run / record["path"] / "attempts" / attempt).resolve()
        path = Path(ref.manifest).resolve()
        attempt_name = path.parents[2].name
        destinations = [workspace]
        if attempt_name.startswith(attempt + "-r") and attempt_name[len(attempt) + 2:].isdigit():
            destinations.append(workspace / "allocations" / attempt_name[len(attempt) + 2:])
        expected = [w / "eval_handoff" / run.name / spec["id"] / "checkpoints" / attempt_name for w in destinations]
        if (doc.get("retention") != "until_evaluation" or path.parents[2] not in expected
                or path.parent.name != "hf" or path.name != "artifact.json"
                or doc["producer"]["run_id"] != run.name or doc["producer"]["stage_id"] != spec["id"]):
            raise ValueError("Temporary model ownership does not match the completed tuning run")
        files = path.parent / "files"
        if files.is_dir():
            shutil.rmtree(files)
