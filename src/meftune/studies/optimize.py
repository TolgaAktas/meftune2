"""Single-writer ask/tell controller; ordinary pipeline jobs produce the observations."""

import fcntl
import json
import math
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.store import digest, encoded, write_json
from meftune.configuration.compose import ConfigError
from meftune.orchestration.plan import public_settings


def candidates(space):
    result = [{"scheme": "none", "loss": "none", "alpha": 0.0, "ratio": None}]
    result.extend(
        {"scheme": "neftune", "loss": "none", "alpha": alpha, "ratio": None}
        for alpha in space["neftune_alphas"]
    )
    if "paired_candidates" in space:
        if not space["paired_candidates"]:
            raise ValueError("Expected at least one measured paired candidate")
        for arm in space["paired_candidates"]:
            if (set(arm) != {"scheme", "loss", "alpha", "weight"} or arm["loss"] == "none"
                    or not all(math.isfinite(arm[k]) and arm[k] >= 0 for k in ("alpha", "weight"))):
                raise ValueError("Expected an explicit noise, loss, alpha and nonnegative finite weight")
            result.append(dict(arm))
        return result
    result.extend(
        {
            "scheme": scheme,
            "loss": loss,
            "alpha": s["alpha"],
            "ratio": s["gradient_ratio"],
        }
        for scheme in space["noise_schemes"]
        for loss in space["ties"]
        for s in space["strengths"]
    )
    return result


def score_key(row):
    return -row["accuracy"], row["validation_nll"], row["gpu_hours"], row["trial"]


def check_candidate(arms, index):
    if index is not None and not 0 <= index < len(arms):
        raise ConfigError(f"Candidate index must be in [0, {len(arms) - 1}]")


def study(root, scope, arms, run, *, candidate_index=None):
    import optuna
    from optuna.trial import TrialState

    check_candidate(arms, candidate_index)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    scope_id = digest(encoded([scope, arms]))
    with (root / "owner.lock").open("ab") as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX)
        storage = optuna.storages.RDBStorage("sqlite:///" + str(root / "study.sqlite3"))
        resources.callback(storage.engine.dispose)
        resources.callback(storage.remove_session)
        registry = optuna.create_study(
            study_name="meftune",
            storage=storage,
            direction="maximize",
            load_if_exists=True,
        )
        if registry.user_attrs.get("scope", scope_id) != scope_id:
            raise ValueError(
                "Study exists with different data, model or search protocol"
            )
        registry.set_user_attr("scope", scope_id)
        labels = [digest(encoded(a))[:16] for a in arms]
        if len(labels) != len(set(labels)):
            raise ValueError("Duplicate study candidate")
        for label in labels:
            registry.enqueue_trial({"candidate": label}, skip_if_exists=True)
        if candidate_index is None:
            pending = registry.get_trials(
                deepcopy=False, states=(TrialState.RUNNING, TrialState.WAITING)
            )
            pending.sort(key=lambda t: (t.state != TrialState.RUNNING, t.number))
        else:
            pending = [registry.trials[candidate_index]]
            active = registry.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
            if pending[0].state == TrialState.WAITING and any(
                t.number != candidate_index for t in active
            ):
                raise ConfigError(
                    f"Resume interrupted candidate {active[0].number} before starting another"
                )
        study_id = storage.get_study_id_from_name(registry.study_name)
        for item in pending:
            if item.state == TrialState.COMPLETE:
                continue
            if candidate_index is None and item.state == TrialState.WAITING:
                trial = registry.ask()
            else:
                trial_id = storage.get_trial_id_from_study_id_trial_number(
                    study_id, item.number
                )
                if item.state == TrialState.WAITING:
                    if not storage.set_trial_state_values(trial_id, TrialState.RUNNING):
                        raise ValueError(f"Could not claim candidate {item.number}")
                elif item.state != TrialState.RUNNING:
                    raise ValueError(
                        f"Unexpected state for candidate {item.number}: {item.state}"
                    )
                trial = optuna.trial.Trial(registry, trial_id)
            label = trial.suggest_categorical("candidate", labels)
            if trial.number != item.number or label != labels[item.number]:
                raise ValueError(
                    "Stored Optuna trial differs from its registered candidate"
                )
            candidate = arms[item.number]
            trial_dir = root / f"trial-{trial.number:03d}"
            trial_dir.mkdir(exist_ok=True)
            path = trial_dir / "result.json"
            if not path.exists():
                observation = run(trial.number, candidate)
                required = [
                    "accuracy",
                    "validation_nll",
                    "gpu_hours",
                    "weight",
                    "eligible",
                ]
                if (
                    any(not math.isfinite(observation[k]) for k in required)
                    or observation["eligible"] < 1
                ):
                    raise ValueError(
                        "Trial result has missing or nonfinite measurements"
                    )
                write_json(
                    path,
                    {
                        "trial": trial.number,
                        "candidate": candidate,
                        **observation,
                        "scope_digest": scope_id,
                    },
                )
            row = json.loads(path.read_bytes())
            trial.set_user_attr("result_sha256", digest(path.read_bytes()))
            registry.tell(trial, row["accuracy"])
        rows = [
            json.loads((root / f"trial-{t.number:03d}/result.json").read_bytes())
            for t in registry.trials
            if t.state == TrialState.COMPLETE
        ]
        if candidate_index is not None:
            selected = next(r for r in rows if r["trial"] == candidate_index)
            if len(rows) < len(arms):
                return selected
        if len(rows) != len(arms):
            raise ValueError("Incomplete trial accounting")
        groups = {}
        for r in rows:
            arm = r["candidate"]
            name = arm["scheme"] + "_" + arm["loss"]
            groups.setdefault(name, []).append(r)
            if arm["loss"] != "none":
                groups.setdefault("meftune", []).append(r)
        recipes = {}
        for name, group in groups.items():
            best = min(group, key=score_key)
            content = {"scope": scope, **best, "selection": "accuracy_nll_gpu_hours"}
            fingerprint = digest(encoded(content))
            write_json(root / "recipes" / (fingerprint + ".json"), content)
            recipes[name] = fingerprint
        write_json(root / "selection.json", recipes)
        return recipes if candidate_index is None else selected


def read_output(ledger, kind, name, filename):
    (stage,) = [s for s in ledger["stages"] if s["id"] == kind]
    _, stage_manifest = load_ref(ArtifactRef(**stage["manifest"]))
    ref = ArtifactRef(**stage_manifest["outputs"][name])
    store, inventory = load_ref(ref)
    (entry,) = [x for x in inventory["files"] if x["path"] == filename]
    payload, _ = store.read_version("files/" + filename)
    if payload is None or digest(payload) != entry["sha256"]:
        raise ValueError("Published study observation failed its digest check")
    return json.loads(payload)


def run_study(experiment, space, root, *, candidate_index=None):
    from copy import deepcopy

    from meftune.infrastructure.local import require_controller

    from meftune.orchestration.controller import reconcile
    from meftune.orchestration.ledger import initialize, workspace
    from meftune.orchestration.plan import build_plan

    require_controller()
    if "strengths" in space and "paired_candidates" not in space:
        raise ConfigError("Run standalone calibration and supply its explicit sweep.json via --sweep-file")
    if "paired_candidates" in space:
        if (space["model"] != {"source": experiment.model.source, "revision": experiment.model.revision}
                or space["tuning_data_digest"] != experiment.artifacts["tune"].digest):
            raise ConfigError("Standalone calibration differs from the study model or tuning data")
    for name, roster_hash in space.get("registered_rosters", {}).items():
        ref = experiment.artifacts[name]
        _, inventory = load_ref(ArtifactRef(**asdict(ref)))
        if inventory.get("producer", {}).get("fence") != roster_hash:
            raise ConfigError(f"Artifact {name!r} differs from the registered roster")
    scope = public_settings(asdict(experiment))
    # Cosmetic overrides must not create another Optuna study or repeat paid trials.
    scope["tracking"] = {"project": experiment.tracking.project, "enabled": experiment.tracking.enabled}
    if experiment.deployment.ec2 is None:
        scope["deployment"].pop("ec2", None)  # Preserve existing study fingerprints.
    ids = {s.kind: s.id for s in experiment.stages}
    for required in ("sft", "infer", "evaluate"):
        if required not in ids:
            raise ValueError("Study trial needs a " + required + " stage")
    (training,) = [s for s in experiment.stages if s.kind == "sft"]
    if "validation" not in training.inputs:
        raise ValueError(
            "Study requires a prepared development split for validation NLL"
        )

    def run(number, candidate):
        cfg = deepcopy(experiment)
        cfg.tracking.name_prefix = cfg.tracking.name_prefix or "Tuning"
        cfg.tracking.name_suffixes.append(f"Trial {number:03d}")
        cfg.tracking.tags.append("tuning")
        fit = next(s for s in cfg.stages if s.kind == "sft")
        configure(fit, candidate)
        name = (
            "study-"
            + digest(encoded([str(Path(root).resolve()), scope, space]))[:12]
            + f"-{number:03d}"
        )
        path = workspace(cfg.run_root, name)
        if not path.exists():
            initialize(build_plan(cfg), cfg, name)
        ledger = reconcile(path, retry_failed=True)
        metrics = read_output(ledger, ids["sft"], "metrics", "metrics.json")
        if "weight" in candidate and metrics["tie_weight"] != candidate["weight"]:
            raise ValueError("Trained tying weight differs from the registered explicit weight")
        scores = read_output(ledger, ids["evaluate"], "metrics", "metrics.json")[
            "endpoints"
        ]
        if len(scores) != 1 or scores[0]["decoding_profile"] != "greedy":
            raise ValueError(
                "Registered study requires one greedy development endpoint and final checkpoint"
            )
        scored = scores[0]
        return {
            "run_id": name,
            "accuracy": scored["accuracy"],
            "eligible": scored["eligible"],
            "validation_nll": metrics["validation_nll"],
            "gpu_hours": metrics["gpu_hours"]
            + read_output(ledger, ids["infer"], "predictions", "manifest.json")[
                "gpu_hours"
            ],
            "weight": metrics["tie_weight"],
            **({"convergence": metrics["convergence"]} if "convergence" in metrics else {}),
        }

    return study(root, scope, candidates(space), run, candidate_index=candidate_index)


def configure(stage, candidate):
    obj = stage.objective
    obj.num_views = 2 if candidate["loss"] != "none" else 1
    obj.noise.scheme = candidate["scheme"]
    obj.noise.alpha = candidate["alpha"]
    if obj.noise.scheme == "fixed_reference" and obj.noise.reference_length is None:
        obj.noise.reference_length = 1024
    obj.tying.loss = candidate["loss"]
    obj.tying.weight = candidate.get("weight", 1.0 if obj.num_views == 2 else 0.0)
    stage.gradient_ratio = candidate.get("ratio")


def apply_recipe(stage):
    path = Path(stage.recipe_ref)
    payload = path.read_bytes()
    if path.stem != digest(payload):
        raise ValueError("Recipe digest mismatch")
    doc = json.loads(payload)
    if "weight" in doc["candidate"] and doc["candidate"]["weight"] != doc["weight"]:
        raise ValueError("Recipe weight differs from the explicit study candidate")
    configure(stage, doc["candidate"])
    stage.gradient_ratio = None
    stage.objective.tying.weight = doc["weight"]
