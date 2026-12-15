"""Qualify SFT microbatches with the production two-view trainer and ZeRO-2."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from meftune.artifacts.store import digest, encoded, write_json
from meftune.orchestration.run_labels import run_labels


def select_batch(results, max_device_fraction):
    successful = [result for result in results if result["fits"]]
    if not results or not results[0]["fits"] or len({r["useful_tokens"] for r in successful}) != 1:
        raise ValueError("Speed comparisons require a baseline and identical measured token exposure")
    eligible = [result for result in successful if result["fraction"] <= max_device_fraction]
    if not eligible:
        raise ValueError("No measured throughput setting meets the device memory margin")
    winner = max(eligible, key=lambda r: r["useful_tokens_s"])
    return winner, winner["useful_tokens_s"] / results[0]["useful_tokens_s"]


def plain_probe_settings(plan):
    from meftune.configuration.compose import typed
    from meftune.configuration.schema import SFT

    fit, = [s for s in plan["stages"] if s["kind"] == "sft"]
    raw = {k: fit[k] for k in ("id", "kind", "inputs", "resources")}
    stage = typed(SFT, {**raw, "outputs": list(fit["outputs"]), **fit["settings"]}, fit["id"])
    obj = stage.objective
    if (obj.num_views != 1 or obj.noise.scheme != "none" or obj.noise.alpha != 0 or
            obj.tying.weight != 0 or stage.gradient_ratio is not None or stage.recipe_ref):
        raise ValueError("Plain batch measurement requires one noise-free view without tying, calibration or a recipe")
    binding = fit["inputs"]["model"]
    if not binding.startswith("config://"):
        raise ValueError("Plain batch measurement needs a bound base model")
    spec = dict(model=plan["bindings"][binding.removeprefix("config://")]["settings"],
                max_length=stage.sft_config["max_length"], seed=stage.sft_config["seed"],
                attention=stage.attention_backend, head_chunk_rows=stage.head_chunk_rows)
    return stage, spec


def train(args, spec, stage=None):
    import torch
    import torch.distributed as dist
    import pyarrow.parquet as pq
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
    from trl import SFTConfig
    from meftune.configuration.compose import compose_experiment
    from meftune.training.sft.trainer import ObjectiveSFTTrainer

    plain = stage is not None
    if not plain:
        cfg = compose_experiment("sft_only", config_dir=args.config.parent.parent)
        stage = cfg.stages[-1]
        stage.objective.noise.scheme, stage.objective.noise.alpha = "neftune", 5.0
        stage.objective.tying.loss, stage.objective.tying.weight = args.loss, args.weight
    model = spec["model"]
    path = model["source"]
    if not Path(path).is_dir():
        path = snapshot_download(path, revision=model["revision"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    micro, world = args.micro, int(os.environ["WORLD_SIZE"])
    accum = 3 if args.mode == "speed" and micro == 1 else 1
    if plain:
        accum = stage.sft_config["gradient_accumulation_steps"]
    batch = world * micro * accum
    if args.mode == "capacity":
        source = pq.ParquetFile(args.capacity_data or args.data)
        lengths = source.read(columns=["length"]).column(0).to_numpy()
        index = int(lengths.argmax())
        if int(lengths[index]) != spec["max_length"]:
            raise ValueError("Capacity probe requires an intact example at the declared maximum")
        offset = 0
        for group in range(source.num_row_groups):
            size = source.metadata.row_group(group).num_rows
            if index < offset + size:
                row = source.read_row_group(group).slice(index - offset, 1).to_pylist()[0]
                break
            offset += size
        data = Dataset.from_list([dict(row, meftune_ordinal=index)]).select([0] * (batch * 2))
    else:
        if args.examples % batch:
            raise ValueError("Speed cohort must contain complete global updates")
        # Reuse the same measured rows. One separate warmup update initializes
        # optimizer state and kernels before the common timed cohort begins.
        rows = Dataset.from_parquet(str(args.data))
        measured_ids = list(range(args.examples))
        if args.bucket_updates:
            from meftune.training.sft.batching import length_bucket_order
            lengths = list(rows.select(measured_ids)["length"])
            measured_ids = length_bucket_order(lengths, batch, args.bucket_updates, spec["seed"])
        ids = list(range(args.examples, args.examples + batch)) + measured_ids
        data = rows.select(ids).add_column("meftune_ordinal", ids)
    fit = {**stage.sft_config, "max_length": spec["max_length"], "per_device_train_batch_size": micro,
           "gradient_accumulation_steps": accum, "output_dir": str(args.output / "scratch"),
           "train_sampling_strategy": "sequential", "num_train_epochs": 1, "seed": spec["seed"],
           "report_to": "none", "save_strategy": "no", "logging_strategy": "no", "disable_tqdm": True,
           "learning_rate": stage.sft_config.get("learning_rate", 2e-5),
           "optim": stage.sft_config.get("optim", "adamw_torch"),
           "dataloader_num_workers": stage.sft_config.get("dataloader_num_workers", 2)}
    options = SFTConfig(**fit)
    net = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=spec["attention"])
    trainer = ObjectiveSFTTrainer.for_prepared(net, data, tok, options, objective=stage.objective, chunk_size=spec["head_chunk_rows"])
    dev = trainer.args.device
    counters = torch.zeros(3, device=dev, dtype=torch.int64)
    original = trainer.compute_loss
    def loss(model, inputs, *a, **kw):
        counters[0] += inputs["attention_mask"].sum()
        counters[1] += inputs["attention_mask"].numel()
        counters[2] += inputs["attention_mask"].shape[0]
        return original(model, inputs, *a, **kw)
    trainer.compute_loss = loss

    class Measure(TrainerCallback):
        def on_train_begin(self, *unused, **kw):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            self.begin = time.monotonic()

        def on_step_end(self, settings, state, control, **kw):
            if state.global_step == 1 and args.mode == "speed":
                torch.cuda.synchronize()
                dist.barrier()
                counters.zero_()
                self.begin = time.monotonic()

    observer = Measure()
    trainer.add_callback(observer)
    trainer.train()
    torch.cuda.synchronize()
    seconds = torch.tensor(time.monotonic() - observer.begin, device=dev)
    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
    dist.all_reduce(counters)
    free, total = torch.cuda.mem_get_info(dev)
    # Include CUDA/NCCL allocations outside PyTorch as observed at the end of fit.
    used = torch.cuda.max_memory_reserved(dev) + max(0, total - free - torch.cuda.memory_reserved(dev))
    size = torch.tensor([used / total, used / 2**30, torch.cuda.max_memory_allocated(dev) / 2**30], device=dev)
    per_rank = [torch.empty_like(size) for _ in range(world)]
    dist.all_gather(per_rank, size)
    dist.all_reduce(size, op=dist.ReduceOp.MAX)
    engine = trainer.model_wrapped
    if (engine.zero_optimization_stage(), engine.train_micro_batch_size_per_gpu(), engine.train_batch_size()) != (2, micro, batch):
        raise RuntimeError("Trainer did not use the requested ZeRO-2 batch")
    if trainer.is_world_process_zero():
        tokens, padded_total, examples = counters.tolist()
        if args.mode == "speed" and examples != args.examples:
            raise RuntimeError("Throughput cohort count changed")
        write_json(args.output / args.trial_file, dict(mode=args.mode, loss=args.loss, micro=micro, accumulation=accum,
            global_batch=batch, length_bucket_updates=args.bucket_updates, examples=examples, useful_tokens=tokens, padding_tokens=padded_total-tokens,
            seconds=seconds.item(), useful_tokens_s=tokens/seconds.item(), fraction=size[0].item(),
            peak_device_gb_per_rank=[r[1].item() * 2**30 / 1e9 for r in per_rank],
            peak_device_gib=size[1].item(), peak_allocated_gib=size[2].item(), fits=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--plain-plan", type=Path, help="Frozen plain SFT plan for a torchrun batch measurement")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--capacity-data", type=Path, help="Prepared model-matched data containing an intact exact-cap example")
    p.add_argument("--sweep", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--bucket-updates", type=int, default=0)
    p.add_argument("--micro", type=int)
    p.add_argument("--loss", default="jsd")
    p.add_argument("--mode", choices=["capacity", "speed"])
    p.add_argument("--weight", type=float)
    p.add_argument("--examples", type=int)
    p.add_argument("--trial-file")
    args = p.parse_args()
    if args.plain_plan:
        stage, spec = plain_probe_settings(json.loads(args.plain_plan.read_bytes()))
        if not args.micro or not args.trial_file or not args.mode or (args.mode == "speed" and not args.examples):
            p.error("specify a microbatch, measurement mode, trial file and speed cohort size")
        args.loss = "none"
        args.output.mkdir(parents=True, exist_ok=True)
        return train(args, spec, stage)
    if not args.sweep:
        p.error("--config requires --sweep")
    cfg = yaml.safe_load(args.config.read_text())
    grid = json.loads(args.sweep.read_text())
    cfg = {**yaml.safe_load((args.config.parent / cfg["calibration"]).read_text()), **cfg}
    labels = cfg.pop("tracking", {})
    spec = {**cfg, "model": grid["model"]}
    if args.micro is not None:
        return train(args, spec)
    prepared = json.loads((args.data.parent / "preparation.json").read_text())
    if (prepared["data_digest"] != grid["tuning_data_digest"]
            or any(prepared["tokenizer"][k] != grid["model"][k] for k in ("source", "revision"))):
        raise ValueError("Batch qualification requires matching model and registered prepared tuning data")
    args.output.mkdir(parents=True, exist_ok=True)
    capacity_data = args.capacity_data or args.data
    cap_meta = json.loads((capacity_data.parent / "preparation.json").read_text())
    if cap_meta["tokenizer"] != prepared["tokenizer"]:
        raise ValueError("Capacity and speed corpora must use the same tokenizer revision")
    identity = digest(encoded([grid, prepared, cap_meta, cfg, args.devices, digest(Path(__file__).read_bytes())]))
    identity_file = args.output / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Batch qualification inputs changed. Use a new output directory.")
    write_json(identity_file, identity)
    import wandb
    run = wandb.init(project=cfg["tracking_project"], id="batch-"+identity[:16], resume="allow",
                     **run_labels(labels, "batch-qualification", model=grid["model"]["source"]), job_type="batch-qualification")
    def probe(mode, micro, loss="jsd", examples=0, buckets=0):
        stem = f"{mode}-{loss}-{micro}-{examples}" + (f"-bucket{buckets}" if buckets else "")
        target = args.output / (stem + ".json")
        if not target.exists():
            w = next(a["weight"] for a in grid["paired_candidates"] if a["loss"] == loss and a["alpha"] == 5 and a["scheme"] == "neftune")
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.devices}",
                   __file__, "--config", str(args.config), "--data", str(args.data), "--sweep", str(args.sweep),
                   "--capacity-data", str(capacity_data), "--output", str(args.output), "--trial-file", target.name, "--mode", mode,
                   "--micro", str(micro), "--loss", loss, "--weight", str(w), "--examples", str(examples),
                   "--bucket-updates", str(buckets)]
            log = args.output / (stem + ".log")
            with log.open("w") as stream:
                rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
            if rc:
                if "out of memory" not in log.read_text(errors="replace").lower():
                    raise RuntimeError(f"Batch probe failed. See {log}")
                write_json(target, dict(fits=False, mode=mode, micro=micro, loss=loss, reason="cuda_oom"))
        result = json.loads(target.read_text())
        print(result, flush=True)
        run.log({"probe/"+k:v for k,v in result.items()})
        return result

    def safe(micro):
        trial = probe("capacity", micro)
        return trial["fits"] and trial["fraction"] <= cfg["max_device_fraction"]

    lo, hi = 0, 1
    while safe(hi):
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if safe(mid):
            lo = mid
        else:
            hi = mid
    if not lo:
        raise ValueError("No microbatch meets the configured memory margin")
    # Verify the limit across all paired objectives before selecting a shared batch.
    for loss in sorted({a["loss"] for a in grid["paired_candidates"]} - {"jsd"}):
        while lo:
            r = probe("capacity", lo, loss)
            if r["fits"] and r["fraction"] <= cfg["max_device_fraction"]:
                break
            lo -= 1
    if not lo:
        raise ValueError("No common batch for the registered losses")
    choices = sorted({1, min(3, lo), lo})
    common = math.lcm(*(args.devices * (3 if x == 1 else x) for x in choices))
    cohort = max(1, math.ceil(cfg["throughput_examples"] / common)) * common
    times = [probe("speed", x, "centered_logit_l2", cohort, buckets)
             for buckets in cfg["length_bucket_updates"] for x in choices]
    winner, speedup = select_batch(times, cfg["max_device_fraction"])
    report = dict(identity=identity, safe_capacity=lo, speed_results=times, selected=winner,
                  max_device_fraction=cfg["max_device_fraction"], speedup=speedup)
    write_json(args.output/"batch.json", report)
    run.summary.update({"safe_capacity":lo,"selected_micro":winner["micro"],"speedup":report["speedup"]})
    run.finish()


if __name__ == "__main__":
    main()
