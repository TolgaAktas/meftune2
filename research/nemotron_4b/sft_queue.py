"""Dispatch the matched 4B screen sequentially using the qualified training release."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import fcntl
import importlib.util
import json
from pathlib import Path

import yaml

from meftune.artifacts.store import write_json
from meftune.configuration.compose import compose_experiment
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize
from meftune.orchestration.plan import build_plan


def read(path):
    return json.loads(path.read_bytes())


def matched_plan(queue, arm, common, config_dir, control):
    overrides = [
        *common, f"meftune@_fit.objective={arm['objective']}",
        f"_fit.objective.noise.alpha={arm['alpha']}",
        f"_fit.objective.tying.loss={arm['loss']}", f"_fit.objective.tying.weight={arm['weight']}",
        f"_fit.sft_config.per_device_train_batch_size={arm['microbatch']}",
        f"deployment.ec2.effective_batch_examples={queue['effective_batch']}",
    ]
    evaluation_only = arm.get("final_eval_only", queue.get("final_eval_only", False))
    if evaluation_only:
        overrides.extend(["++_fit.checkpoints.final_eval_only=true", "_fit.sft_config.save_strategy=no",
                          "_fit.convergence_every_steps=0", "++_fit.sft_config.eval_strategy=no"])
        if queue.get("public_reference"):
            overrides.append(f"++_fit.checkpoints.public_reference={queue['public_reference']}")
    cfg = compose_experiment(queue["experiment"], overrides, config_dir)
    cfg.tracking.name_prefix = "SFT tuning"
    cfg.tracking.name_suffixes = ["Nemotron Math 50k"]
    cfg.tracking.tags = ["tuning", "cohort:50k", "round:matched-4b", f"loss:{arm['loss']}", f"alpha:{arm['alpha']}"]
    plan = build_plan(cfg)
    actual = json.loads(json.dumps(asdict(plan)))
    expected = deepcopy(control)
    settings = next(s["settings"] for s in expected["stages"] if s["kind"] == "sft")
    views = 2 if arm["objective"] == "meftune" else 1
    if (views == 2) != (arm["loss"] != "none" and arm["weight"] > 0):
        raise ValueError(f"Invalid tying configuration for {arm['id']}")
    settings["objective"]["num_views"] = views
    settings["objective"]["noise"].update(scheme="neftune", alpha=arm["alpha"])
    settings["objective"]["tying"].update(loss=arm["loss"], weight=arm["weight"])
    accum, rest = divmod(queue["effective_batch"], expected["deployment"]["gpus_per_node"] * arm["microbatch"])
    if not accum or rest:
        raise ValueError("Microbatch must divide the matched global batch")
    settings["sft_config"].update(per_device_train_batch_size=arm["microbatch"], gradient_accumulation_steps=accum)
    if evaluation_only:
        settings["checkpoints"]["final_eval_only"] = True
        if queue.get("public_reference"):
            settings["checkpoints"]["public_reference"] = queue["public_reference"]
        settings["convergence_every_steps"] = 0
        settings["sft_config"].update(save_strategy="no", eval_strategy="no")
    expected["tracking"].update({k: getattr(cfg.tracking, k) for k in ("name_prefix", "name_suffixes", "tags")})
    expected["fingerprint"] = plan.fingerprint
    if actual != expected or settings["gradient_ratio"] is not None or settings["recipe_ref"] is not None:
        raise ValueError(f"{arm['id']} differs from the matched control outside the declared settings")
    return cfg, plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", type=Path, default=Path(__file__).with_name("sft_queue.yaml"))
    p.add_argument("--config-dir", type=Path, required=True)
    p.add_argument("--overrides", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--publisher", type=Path, help="Optional evaluation publisher for an older training release")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.publisher:
        spec = importlib.util.spec_from_file_location("eval_history", args.publisher)
        publisher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(publisher)
    else:
        from meftune.orchestration import eval_history as publisher
    queue = yaml.safe_load(args.queue.read_text())
    control = read(args.control / "plan.json")
    if (args.control.name != queue["control"] or control["fingerprint"] != queue["control_fingerprint"]
            or read(args.control / "ledger.json")["status"] != "succeeded"):
        raise ValueError("Expected the completed registered plain-SFT control")
    jobs = []
    for arm in queue["arms"]:
        cfg, plan = matched_plan(queue, arm, read(args.overrides), args.config_dir, control)
        jobs.append((arm["id"], cfg, plan))
    manifest = [{"run": name, "plan": plan.fingerprint} for name, _, plan in jobs]
    if len({name for name, _, _ in jobs}) != len(jobs):
        raise ValueError("Run IDs must be unique")
    print(json.dumps(manifest), flush=True)
    if not args.execute:
        return
    args.workspace.mkdir(parents=True, exist_ok=True)
    with (args.workspace / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = args.workspace / "queue.json"
        if receipt.exists() and read(receipt) != manifest:
            raise ValueError("Queue membership or run settings changed on restart")
        write_json(receipt, manifest)
        for name, cfg, plan in jobs:
            run = args.control.parent / name
            if not run.exists():
                initialize(plan, cfg, name)
            if read(run / "plan.json")["fingerprint"] != plan.fingerprint:
                raise ValueError(f"Different plan already uses {name}")
        for name, _, _ in jobs:
            run = args.control.parent / name
            print(f"Processing {name}", flush=True)
            if read(run / "ledger.json")["status"] != "succeeded":
                reconcile(run, retry_failed=True)
            if read(run / "ledger.json")["status"] != "succeeded":
                raise RuntimeError(f"Incomplete pipeline for {name}")
            receipt = args.workspace / (name + ".evaluation.json")
            if not receipt.exists():
                posted = publisher.publish_evaluation(run, "score", entity=queue["entity"])
                if len(posted) != 1 or list(posted.values()) != [[queue["expected_step"]]]:
                    raise RuntimeError(f"Unexpected W&B publication for {name}: {posted}")
                write_json(receipt, posted)
            if queue.get("public_reference"):
                from meftune.artifacts.tuning_weights import release_evaluated_weights
                if __package__:
                    from .public_benchmarks import evaluate
                else:
                    from public_benchmarks import evaluate
                result = evaluate(run, args.control.parent / queue["public_reference"], publisher, queue["entity"])
                release_evaluated_weights(run, read(run / "plan.json"), read(run / "ledger.json"),
                                          public_checkpoint=result["checkpoint"])
            print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
