"""Run the registered 4B study and refit its winning MEFTune recipe on all eligible data."""

import json
from argparse import ArgumentParser
from pathlib import Path

import yaml

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.store import digest, encoded
from meftune.configuration.compose import compose_experiment
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize, workspace
from meftune.orchestration.plan import build_plan
from meftune.studies.optimize import run_study


def campaign(bindings_path, study_root, common, trial_only, sweep_file):
    here = Path(__file__).resolve().parent
    bindings = json.loads(bindings_path.read_bytes())
    roster = json.loads((here / "memberships/manifest.json").read_bytes())
    space = yaml.safe_load(sweep_file.read_text())
    if "paired_candidates" not in space:
        raise ValueError("Expected a completed standalone calibration grid")

    def bound(names):
        overrides = []
        for name, membership in names.items():
            ref = ArtifactRef(**bindings[name])
            _, inventory = load_ref(ref)
            producer = inventory["producer"]
            if (ref.kind != "sft_data" or producer["membership"] != membership
                    or producer["fence"] != roster["splits"][membership]["sha256"]):
                raise ValueError(f"Wrong registered input for {name}")
            for field in ("digest", "manifest"):
                overrides.append(f"artifacts.{name}.{field}={json.dumps(bindings[name][field])}")
        return overrides

    trial = compose_experiment("registered_tuning_final_only", [
        *common, *trial_only, *bound({"tune": "tune", "dev": "development"})
    ])
    final_inputs = bound({"train": "full_sft", "dev": "development"})
    study_root = study_root.resolve()
    run_study(trial, space, study_root, candidate_index=11)
    selected = run_study(trial, space, study_root)
    recipe = study_root / "recipes" / (selected["meftune"] + ".json")
    final = compose_experiment("registered_full_sft_evaluate", [
        *common, *final_inputs, f"_fit.recipe_ref={json.dumps(str(recipe))}"
    ])
    plan = build_plan(final)
    run_id = "full-meftune-" + digest(encoded([plan.fingerprint, selected["meftune"]]))[:16]
    path = workspace(final.run_root, run_id)
    if not path.exists():
        initialize(plan, final, run_id)
    return reconcile(path, retry_failed=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bindings", required=True, type=Path)
    parser.add_argument("--study-root", required=True, type=Path)
    parser.add_argument("--sweep-file", type=Path, required=True, help="Model-specific sweep.json from calibrate.py")
    parser.add_argument("--common", action="append", default=[], help="Hydra override for both tuning and final SFT")
    parser.add_argument("--trial-only", action="append", default=[], help="Hydra override for tuning stages")
    args = parser.parse_args()
    print(json.dumps(campaign(args.bindings, args.study_root, args.common, args.trial_only, args.sweep_file)))
