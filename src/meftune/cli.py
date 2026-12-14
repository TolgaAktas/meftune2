import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.store import ArtifactError
from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.infrastructure.local import RunError, require_controller
from meftune.orchestration.controller import reconcile
from meftune.orchestration.ledger import initialize, status, workspace
from meftune.orchestration.plan import build_plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="meftune")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "Print the ordered run plan"),
        ("run", "Execute a new run"),
        ("submit", "Detach one controller for an EC2 or Slurm run"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--experiment", required=True, help="Preset under configs/experiments/"
        )
        cmd.add_argument(
            "--config-dir", type=Path, help="Use a custom Hydra configuration root"
        )
        if name in ("run", "submit"):
            cmd.add_argument(
                "--run-id", help="Name the new run (default: generated UUID)"
            )
        cmd.add_argument("overrides", nargs="*", help="Hydra overrides after --")
    for name, help_text in (
        ("status", "Read the durable run ledger"),
        ("resume", "Reconcile a local run"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("run_id")
        cmd.add_argument("--run-root", type=Path, default=Path("run_artifacts"))
    report = commands.add_parser(
        "report", help="Paired contrasts on one registered endpoint"
    )
    sources = report.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--items", type=Path, help="JSONL with arm, seed, problem_id and accuracy"
    )
    sources.add_argument(
        "--cohort",
        nargs=4,
        action="append",
        metavar=("ARM", "SEED", "ITEM_SCORES", "CHECKPOINT"),
        help="Use a committed evaluation scores/items.jsonl and one checkpoint",
    )
    report.add_argument(
        "--endpoint", help="Dataset source ID when reading stage scores"
    )
    report.add_argument("--profile", default="greedy")
    report.add_argument("--candidate", required=True)
    report.add_argument("--baseline", dest="baselines", action="append", required=True)
    report.add_argument("--bootstrap-seed", type=int, default=17)
    report.add_argument("--replicates", type=int, default=10000)
    report.add_argument("--margin-pp", type=float)
    study = commands.add_parser(
        "study", help="Run or resume the registered short-training study"
    )
    sweep = study.add_mutually_exclusive_group(required=True)
    sweep.add_argument("--sweep")
    sweep.add_argument("--sweep-file", type=Path, help="Explicit study grid from standalone calibration")
    study.add_argument("--experiment", default="registered_trial")
    study.add_argument("--config-dir", type=Path)
    study.add_argument("--root", type=Path)
    study.add_argument("--candidate", type=int, metavar="INDEX",
                       help="Execute or inspect only this zero-based candidate in the registered design")
    study.add_argument(
        "--bindings", type=Path, default=Path("run_artifacts/nemotron-4b-bindings.json")
    )
    study.add_argument(
        "--list", action="store_true", help="List the trial design without executing it"
    )
    study.add_argument("overrides", nargs="*")
    image = commands.add_parser(
        "image", help="Build digest-pinned runtime container and AMI releases"
    )
    build = image.add_subparsers(dest="image_command", required=True).add_parser(
        "build"
    )
    build.add_argument("--spec", type=Path, required=True)
    build.add_argument("--containers-only", action="store_true",
                       help="Build and publish both ECR runtimes without creating AMIs")
    build.add_argument(
        "--output", type=Path, default=Path("run_artifacts/images/release.json")
    )
    build.add_argument(
        "--plan",
        action="store_true",
        help="Inspect build inputs without allocating resources",
    )
    rotate = commands.add_parser("reconcile-checkpoints", help="Reapply the recorded native retention policy")
    rotate.add_argument("--queue", required=True, type=Path, help="Checkpoint jobs directory on shared storage")
    args = parser.parse_args(argv)
    try:
        require_controller()
        if args.command == "reconcile-checkpoints":
            from meftune.artifacts.checkpoints import rotate_native

            if not args.queue.is_dir():
                raise ArtifactError("Checkpoint queue directory is missing")
            rotate_native(args.queue)
            result = {"queue": str(args.queue.resolve()), "status": "reconciled"}
        elif args.command == "image":
            from meftune.infrastructure.images import image_build

            result = image_build(args.spec, args.output, preview=args.plan, containers_only=args.containers_only)
        elif args.command == "study":
            from importlib.resources import files

            from omegaconf import OmegaConf

            from meftune.studies.optimize import candidates, check_candidate, run_study

            config_dir = args.config_dir or Path(str(files("meftune.configs")))
            grid_path = args.sweep_file or config_dir / "sweeps" / (args.sweep + ".yaml")
            space = OmegaConf.to_container(OmegaConf.load(grid_path), resolve=True)
            if args.list:
                design = candidates(space)
                check_candidate(design, args.candidate)
                result = design if args.candidate is None else design[args.candidate]
            else:
                overrides = list(args.overrides)
                if args.experiment == "registered_trial" and args.bindings.is_file():
                    bindings = json.loads(args.bindings.read_bytes())
                    overrides = [
                        f"artifacts.{name}.{k}={json.dumps(bindings[name][k])}"
                        for name in ("tune", "dev")
                        for k in ("manifest", "digest")
                    ] + overrides
                cfg = compose_experiment(args.experiment, overrides, config_dir)
                result = run_study(
                    cfg, space, args.root or Path(cfg.run_root) / "studies" / grid_path.stem,
                    candidate_index=args.candidate,
                )
        elif args.command == "report":
            from meftune.stages.report import paired_report

            if args.items:
                rows = [
                    json.loads(line) for line in args.items.read_text().splitlines()
                ]
            else:
                from meftune.stages.report import joined_scores

                rows = joined_scores(args.cohort, args.endpoint, args.profile)
            result = paired_report(
                rows,
                args.candidate,
                args.baselines,
                seed=args.bootstrap_seed,
                replicates=args.replicates,
                margin_pp=args.margin_pp,
            )
        elif args.command in ("plan", "run", "submit"):
            config = compose_experiment(
                args.experiment, args.overrides, args.config_dir
            )
            plan = build_plan(config)
            if args.command == "plan":
                result = asdict(plan)
            else:
                if args.command == "submit" and config.deployment.backend not in {"slurm", "ec2_single"}:
                    raise RunError("submit requires an EC2 or Slurm deployment")
                run = initialize(plan, config, args.run_id)
                print(f"Run {run.name} at {run}", file=sys.stderr, flush=True)
                if args.command == "submit":
                    import subprocess

                    with (run / "controller.log").open("ab") as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-m",
                                "meftune.cli",
                                "resume",
                                run.name,
                                "--run-root",
                                str(run.parent),
                            ],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=log,
                            start_new_session=True,
                        )
                    result = {
                        "run_id": run.name,
                        "controller_pid": proc.pid,
                        "workspace": str(run),
                    }
                else:
                    result = reconcile(run, retry_failed=False)
        else:
            run = workspace(args.run_root, args.run_id)
            result = (
                status(run)
                if args.command == "status"
                else reconcile(run, retry_failed=True)
            )
    except (ConfigError, RunError, ArtifactError, OSError) as exc:
        print(f"meftune: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
