"""Measure per-model tie gradients offline and emit explicit, immutable study grids."""
import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from meftune.artifacts.store import digest, encoded, write_json
from meftune.configuration.compose import compose_experiment
from meftune.orchestration.run_labels import run_labels


def cells(grid):
    alphas = sorted({s["alpha"] for s in grid["strengths"]})
    return list(product(grid["noise_schemes"], grid["ties"], alphas))


def direct_space(grid, model, panel, records):
    factors = {(r["scheme"], r["loss"], r["alpha"]): r["weight"] for r in records}
    if (len(factors) != len(records) or set(factors) != set(cells(grid))
            or any(not math.isfinite(x) or x <= 0 for x in factors.values())):
        raise ValueError("Expected one positive measured conversion for every calibration cell")
    arms = []
    for scheme, loss in product(grid["noise_schemes"], grid["ties"]):
        for s in grid["strengths"]:
            alpha = s["alpha"]
            arms.append(dict(scheme=scheme, loss=loss, alpha=alpha,
                             weight=factors[scheme, loss, alpha] * s["gradient_ratio"]))
    return {k: grid[k] for k in ("training_samples", "max_tokens_per_sample", "registered_rosters", "neftune_alphas")} | {
        "model": model, "tuning_data_digest": panel["data_digest"],
        "calibration_digest": digest(encoded(records)), "paired_candidates": arms,
    }


def registered_panel(bindings, grid, count):
    import pyarrow.parquet as pq
    from meftune.artifacts.manifest import ArtifactRef, load_ref, materialize

    ref = ArtifactRef(**json.loads(bindings.read_text())["tune"])
    _, manifest = load_ref(ref)
    if ref.kind != "sft_data" or manifest["producer"]["fence"] != grid["registered_rosters"]["tune"]:
        raise ValueError("Expected the registered tuning roster")
    with TemporaryDirectory() as folder:
        data = Path(folder) / "input"
        materialize(ref, data)
        parquet, = data.glob("*.parquet")
        rows = next(pq.ParquetFile(parquet).iter_batches(batch_size=count)).to_pylist()
    return {"data_digest": ref.digest, "rows": rows}


def prepare_panel(model_path, raw, cap):
    from transformers import AutoTokenizer
    from trl.chat_template_utils import get_training_chat_template
    from meftune.models.qwen35 import Qwen35Renderer
    from meftune.stages.prepare_sft import tokenize

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    renderer = Qwen35Renderer(tok)
    template = get_training_chat_template(tok, require_prefix_preservation=False)
    rows = [tokenize({**r, "rendered_token_count": None}, renderer, template) for r in raw]
    if max(r["length"] for r in rows) > cap:
        raise ValueError("A calibration example exceeds the model's length limit")
    return tok, rows


def worker(args, cfg, grid, panel, model):
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText
    from trl import SFTConfig
    from torch.utils.checkpoint import checkpoint
    from functools import partial
    from meftune.training.sft.calibration import calibrate
    from meftune.training.sft.trainer import ObjectiveSFTTrainer

    path = snapshot_download(model["source"], revision=model["revision"], local_files_only=True)
    tok, rows = prepare_panel(path, panel["rows"], cfg["max_length"])
    data = Dataset.from_list(rows)
    fit = compose_experiment("sft_only", config_dir=args.config.parent.parent).stages[-1]
    net = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16,
                                                      attn_implementation=cfg["attention"])
    # Preserve eval-mode kernels and tied embedding derivatives. Recompute decoder
    # layer intermediates on backward, even though normal train() has not run.
    for layer in net.model.language_model.layers:
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
    out = args.output / args.model
    trainer = ObjectiveSFTTrainer.for_prepared(net, data, tok, SFTConfig(
        output_dir=str(out / "scratch" / str(args.worker)), report_to="none", bf16=True,
        per_device_train_batch_size=1, seed=cfg["seed"], max_length=cfg["max_length"]),
        objective=fit.objective, chunk_size=cfg["head_chunk_rows"])
    for i, (scheme, loss, alpha) in enumerate(cells(grid)):
        if i % args.devices != args.worker:
            continue
        target = out / f"cell-{i:02d}.json"
        identity = dict(model=model, panel_digest=digest(encoded(panel)), settings=cfg,
                        loss=loss, alpha=alpha, scheme=scheme,
                        token_digest=digest(encoded([r["input_ids"] for r in rows])))
        if target.exists():
            previous = json.loads(target.read_text())
            if any(previous[k] != v for k, v in identity.items()):
                raise ValueError(f"Calibration settings differ at {target}")
            continue
        obj = trainer.objective
        obj.num_views = 2
        obj.noise.scheme, obj.noise.alpha = scheme, alpha
        obj.noise.reference_length = cfg["fixed_reference_length"]
        obj.tying.loss, obj.tying.weight = loss, 1.0
        torch.cuda.reset_peak_memory_stats()
        measured = calibrate(trainer, data, 1.0, cfg["examples"])
        factor = measured["weight"]
        write_json(target, {**identity, **measured, "lengths": [r["length"] for r in rows],
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "range": [r * factor for r in cfg["range_ratios"]]})
        print(args.model, scheme, loss, alpha, factor, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel", type=Path, help="Previously materialized ordered calibration panel")
    source.add_argument("--bindings", type=Path, help="Registered study input bindings")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--model")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    labels = cfg.pop("tracking", {})
    grid = yaml.safe_load((args.config.parent / cfg["grid"]).read_text())
    if args.bindings:
        panel = registered_panel(args.bindings, grid, cfg["examples"])
        args.output.mkdir(parents=True, exist_ok=True)
        args.panel = args.output / "panel.json"
        if args.panel.exists() and json.loads(args.panel.read_text()) != panel:
            raise ValueError("Existing calibration panel differs from the registered input")
        write_json(args.panel, panel)
    panel = json.loads(args.panel.read_text())
    if args.devices < 1 or len(panel["rows"]) != cfg["examples"]:
        raise ValueError("Check the GPU count and registered calibration panel size")
    names = [args.model] if args.model else cfg["models"]
    for name in names:
        if name not in cfg["models"]:
            raise ValueError(f"Unregistered model {name}")
        model_cfg = yaml.safe_load((args.config.parent.parent / "models" / (name + ".yaml")).read_text())
        model = {k: model_cfg[k] for k in ("source", "revision")}
        if args.worker is not None:
            return worker(args, cfg, grid, panel, model)
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.devices)))).split(",")
        if len(devices) < args.devices:
            raise ValueError("Insufficient visible GPUs")
        def dispatch(rank):
            cmd = [sys.executable, __file__, "--config", str(args.config), "--panel", str(args.panel),
                   "--output", str(args.output), "--devices", str(args.devices), "--model", name, "--worker", str(rank)]
            subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[rank]}, check=True)
        with ThreadPoolExecutor(args.devices) as pool:
            list(pool.map(dispatch, range(args.devices)))
        records = [json.loads((out / f"cell-{i:02d}.json").read_text()) for i in range(len(cells(grid)))]
        space = direct_space(grid, model, panel, records)
        write_json(out / "sweep.json", space)
        if cfg.get("tracking_project"):
            import wandb
            with wandb.init(project=cfg["tracking_project"], **run_labels(labels, "calibration", model=model["source"]),
                            id="cal-" + space["calibration_digest"][:16], resume="allow", job_type="calibration",
                            config={"model": model, "seed": cfg["seed"], "data_digest": panel["data_digest"]}) as run:
                table = wandb.Table(columns=["noise", "tie", "alpha", "conversion", "lambda_min", "lambda_max", "peak_allocated_gib"])
                for record in records:
                    table.add_data(record["scheme"], record["loss"], record["alpha"], record["weight"],
                                   min(record["range"]), max(record["range"]), record["peak_allocated_gib"])
                run.log({"calibration/ranges": table})
        print("Wrote", out / "sweep.json", flush=True)


if __name__ == "__main__":
    main()
