"""Convert archived gradient measurements into explicit lambda values on the CPU."""
import argparse
import csv
import json
import math
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import yaml

from meftune.artifacts.store import digest, encoded, write_json


def export(source, destination, cfg, extra_alphas=(), extra_ratios=()):
    ratios = cfg["range_ratios"]
    if not ratios or len(set(ratios)) != len(ratios) or not all(math.isfinite(r) and r > 0 for r in ratios):
        raise ValueError("Expected distinct positive finite gradient ratios")
    if bool(extra_alphas) != bool(extra_ratios) or set(extra_ratios) - set(ratios):
        raise ValueError("Extra training arms require alphas and ratios from the lookup table")

    destination.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        def writer(name, columns):
            handle = stack.enter_context((destination / name).open("w", newline=""))
            table = csv.writer(handle, lineterminator="\n")
            table.writerow(columns)
            return table

        keys = ["model", "noise_scheme", "tie", "alpha"]
        columns = keys + ["target_percent", "lambda", "achieved_min_percent",
                          "achieved_median_percent", "achieved_max_percent"]
        ranges = writer("lambda_ranges.csv", [
            "model", "revision", *keys[1:], *[f"lambda_target_{r * 100:g}pct" for r in ratios],
            "min_batch_conversion", "max_batch_conversion", "peak_allocated_gib",
        ])
        achieved = writer("all_gradient_ratios.csv", columns)
        scheduled = writer("scheduled_gradient_ratios.csv", columns)
        for name in sorted(cfg["models"]):
            folder = source / name
            grid = json.loads((folder / "sweep.json").read_bytes())
            records = [json.loads(path.read_bytes()) for path in sorted(folder.glob("cell-*.json"))]
            if not records or digest(encoded(records)) != grid["calibration_digest"]:
                raise ValueError(f"Measurement digest mismatch for {name}")
            if set(extra_alphas) - {cell["alpha"] for cell in records}:
                raise ValueError("Cannot schedule an unmeasured alpha")

            rows = {}
            candidates = grid["paired_candidates"].copy()
            for cell in records:
                model, scheme, loss, alpha = cell["model"]["source"], cell["scheme"], cell["loss"], cell["alpha"]
                conversions = [batch["ce_norm"] / batch["tie_norm"] for batch in cell["batches"]]
                factor = median(conversions)
                if cell["target_ratio"] != 1 or factor != cell["weight"] or cell["model"] != grid["model"]:
                    raise ValueError("Archived conversion or model differs from the gradient measurements")
                weights = [factor * ratio for ratio in ratios]
                ranges.writerow([model, cell["model"]["revision"], scheme, loss, alpha, *weights,
                                 min(conversions), max(conversions), cell["peak_allocated_gib"]])
                for ratio, weight in zip(ratios, weights, strict=True):
                    percents = [100 * weight * batch["tie_norm"] / batch["ce_norm"] for batch in cell["batches"]]
                    row = [model, scheme, loss, alpha, ratio * 100, weight,
                           min(percents), median(percents), max(percents)]
                    achieved.writerow(row)
                    rows[scheme, loss, alpha, weight] = row
                    candidate = dict(scheme=scheme, loss=loss, alpha=alpha, weight=weight)
                    # Preserve every previously registered Optuna candidate index.
                    if alpha in extra_alphas and ratio in extra_ratios and candidate not in candidates:
                        candidates.append(candidate)
            grid["paired_candidates"] = candidates
            for candidate in candidates:
                scheduled.writerow(rows[candidate["scheme"], candidate["loss"], candidate["alpha"], candidate["weight"]])
            write_json(destination / f"{name}_sweep.json", grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--extra-alpha", type=float, action="append", default=[])
    parser.add_argument("--extra-ratio", type=float, action="append", default=[])
    args = parser.parse_args()
    export(args.measurements, args.output, yaml.safe_load(args.config.read_text()), args.extra_alpha, args.extra_ratio)
