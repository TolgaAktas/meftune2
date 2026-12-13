import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.store import ArtifactError
from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.infrastructure.local import RunError
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize, status, workspace
from meftune.orchestration.plan import build_plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="meftune")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("plan", "Print the ordered run plan"), ("run", "Execute a new local run")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--experiment", required=True, help="Preset under configs/experiments/")
        cmd.add_argument("--config-dir", type=Path, help="Use a custom Hydra configuration root")
        if name == "run":
            cmd.add_argument("--run-id", help="Name the new run (default: generated UUID)")
        cmd.add_argument("overrides", nargs="*", help="Hydra overrides after --")
    for name, help_text in (("status", "Read the durable run ledger"), ("resume", "Reconcile a local run")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("run_id")
        cmd.add_argument("--run-root", type=Path, default=Path("run_artifacts"))
    args = parser.parse_args(argv)
    try:
        if args.command in ("plan", "run"):
            config = compose_experiment(args.experiment, args.overrides, args.config_dir)
            plan = build_plan(config)
            if args.command == "plan":
                result = asdict(plan)
            else:
                run = initialize(plan, config, args.run_id)
                print(f"Run {run.name} at {run}", file=sys.stderr, flush=True)
                result = reconcile(run, retry_failed=False)
        else:
            run = workspace(args.run_root, args.run_id)
            result = status(run) if args.command == "status" else reconcile(run, retry_failed=True)
    except (ConfigError, RunError, ArtifactError, OSError) as exc:
        print(f"meftune: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
