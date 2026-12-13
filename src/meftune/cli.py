import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.orchestration.plan import build_plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="meftune")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Print a typed, ordered run plan on CPU")
    plan.add_argument("--experiment", required=True, help="Preset under configs/experiments/")
    plan.add_argument("--config-dir", type=Path, help="Use a custom Hydra configuration root")
    plan.add_argument("overrides", nargs="*", help="Hydra overrides after --")
    args = parser.parse_args(argv)
    try:
        config = compose_experiment(args.experiment, args.overrides, args.config_dir)
        result = build_plan(config)
    except ConfigError as exc:
        print(f"meftune: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(result), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
