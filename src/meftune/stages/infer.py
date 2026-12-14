"""Independent checkpoint decoding with restartable, checksummed prediction shards."""

import json
import os
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from time import monotonic

from hydra.utils import get_class

from meftune.artifacts.manifest import ArtifactRef
from meftune.artifacts.models import cache_model_artifact
from meftune.artifacts.store import digest, encoded, write_bytes, write_json
from meftune.configuration.compose import adapter
from meftune.configuration.schema import ModelConfig
from meftune.orchestration.contracts import StageResult
from meftune.stages.tasks import load_tasks
from meftune.stages.vllm_engine import open_engine
from meftune.stages.vllm_worker import VLLM_VERSION


def checkpoints(context, inputs):
    attempt = Path(getattr(context, "allocation_attempt", None) or context.workspace)
    cache = attempt.parents[3] / ".cache/models"
    for bound in inputs.bindings.get("models", []):
        cfg = adapter(bound["settings"], ModelConfig, "models")
        model = get_class(cfg._target_)(cfg, context).resolve(cache)
        yield model.digest, model.path
    for ref in inputs.artifacts.get("models", []):
        root = Path(ref.local_path)
        if ref.kind == "model":
            yield ref.digest, root
        else:
            for entry in json.loads((root / "index.json").read_bytes())["checkpoints"]:
                if "model" in entry:
                    ck = ArtifactRef(**entry["model"])
                    location, _ = cache_model_artifact(ck, cache, tokenizer_only=False)
                    yield ck.digest, location


def draws(cfg):
    if cfg.greedy.enabled:
        yield "greedy", 0, 0.0, 1.0
    if cfg.sampled.enabled:
        for temp in cfg.sampled.temperatures:
            for i in range(cfg.sampled.draws_per_prompt):
                yield f"T={temp:g}", i, temp, cfg.sampled.top_p


def chat_end_token(tokenizer):
    """Read an unambiguous assistant terminator from the checkpoint's template."""
    from jinja2.exceptions import TemplateError

    sentinel = "MeftuneAssistantBoundaryProbe"
    assistant = {"role": "assistant", "content": sentinel, "reasoning_content": ""}
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hello"}, assistant],
            tokenize=False,
            add_generation_prompt=False,
        )
    except TemplateError:
        # Some custom templates require fields only the dataset adapter can supply.
        return None
    if rendered.count(sentinel) != 1:
        return None
    suffix = rendered.split(sentinel)[1].strip()
    if not suffix:
        return None
    token_id = tokenizer.convert_tokens_to_ids(suffix)
    added = tokenizer.added_tokens_decoder.get(token_id)
    if (
        token_id is not None
        and tokenizer.convert_ids_to_tokens(token_id) == suffix
        and (token_id in tokenizer.all_special_ids or getattr(added, "special", False))
    ):
        return token_id
    return None


def checkpoint_decoding(location):
    from transformers import AutoConfig, GenerationConfig

    if (Path(location) / "generation_config.json").is_file():
        cfg = GenerationConfig.from_pretrained(location, local_files_only=True)
    else:
        cfg = GenerationConfig.from_model_config(
            AutoConfig.from_pretrained(location, local_files_only=True)
        )
    eos = cfg.eos_token_id
    stop_ids = [] if eos is None else list(eos) if isinstance(eos, list) else [eos]
    # The pinned Transformers release uses top-k 50 for sampled decoding when unset.
    defaults = {
        "top_k": 50 if cfg.top_k is None else cfg.top_k,
        "repetition_penalty": 1.0
        if cfg.repetition_penalty is None
        else cfg.repetition_penalty,
        "min_p": 0.0 if cfg.min_p is None else cfg.min_p,
    }
    return stop_ids, defaults


def prepare_request(
    tokenizer, item, temperature, top_p, seed, maximum, eos, chat_end, defaults
):
    if isinstance(item.prompt, str):
        ids = tokenizer(item.prompt, add_special_tokens=False).input_ids
        stop_ids = eos
    else:
        ids = tokenizer.apply_chat_template(
            item.prompt, tokenize=True, return_dict=True, add_generation_prompt=True
        ).input_ids
        stop_ids = [*eos, chat_end] if chat_end is not None else eos
    return {
        "ids": list(ids),
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": maximum,
            "top_k": defaults["top_k"] if temperature else 0,
            "min_p": defaults["min_p"] if temperature else 0.0,
            "repetition_penalty": defaults["repetition_penalty"],
            # Checkpoint EOS and the chat-only end marker are explicitly enumerated below.
            "ignore_eos": True,
            "seed": seed,
            "stop_token_ids": list(dict.fromkeys(stop_ids)),
            "stop": [s for s in item.stop if s] or None,
            "include_stop_str_in_output": False,
            "skip_special_tokens": True,
        },
    }


def generate_shard(
    generate, tokenizer, chunk, cfg, draw_config, checkpoint, cache, attempt_id
):
    profile, draw, temp, top_p = draw_config
    ck, eos, end_id, defaults = checkpoint
    requests, records = [], []
    for item in chunk:
        seed = int(
            digest(encoded([cfg.seed, item.key, profile, draw]))[:15],
            16,
        )
        requests.append(
            prepare_request(
                tokenizer,
                item,
                temp,
                top_p,
                seed,
                cfg.max_new_tokens,
                eos,
                end_id,
                defaults,
            )
        )
        records.append(
            {
                "source_id": item.source_id,
                "sample_id": item.sample_id,
                "problem_id": item.problem_id,
                "checkpoint_id": ck,
                "decoding_profile": profile,
                "draw_id": str(draw),
                "seed": seed,
                "temperature": temp,
                "top_p": top_p,
            }
        )
    batch_start = monotonic()
    rows = generate(requests)
    elapsed = monotonic() - batch_start
    for record, row in zip(records, rows, strict=True):
        record.update(row)
    payload = b"".join(encoded(r) + b"\n" for r in records)
    write_bytes(cache / "items.jsonl", payload)
    write_json(
        cache / "receipt.json",
        {
            "sha256": digest(payload),
            "count": len(records),
            "attempt_id": attempt_id,
            "decode_seconds": elapsed,
            "output_tokens": sum(r["output_tokens"] for r in records),
        },
    )


class Infer:
    def run(self, context, inputs):
        from accelerate import PartialState
        from transformers import AutoTokenizer

        started = monotonic()
        cfg = context.stage
        # Only the inference interpreter touches CUDA. Ranks coordinate publication on the CPU.
        state = PartialState(
            cpu=True, timeout=timedelta(seconds=cfg.rank_timeout_seconds)
        )
        work = Path(context.workspace)
        attempt = Path(getattr(context, "allocation_attempt", None) or work)
        attempt_id = getattr(context, "attempt_id", work.name)
        out = work / "predictions"
        out.mkdir(exist_ok=True)
        items, _ = load_tasks(context, inputs, cfg.fewshot_seed)
        corpus = list(items.values())
        prompt_digest = digest(encoded([(x.key, x.prompt, x.stop) for x in corpus]))
        engine_spec = {
            "name": "vllm",
            "version": VLLM_VERSION,
            "protocol": 1,
            "dtype": cfg.dtype,
            "attention_backend": cfg.attention_backend,
            "max_num_seqs": cfg.max_num_seqs,
            "gpu_memory_utilization": cfg.gpu_memory_utilization,
            "max_model_len": cfg.max_model_len,
            "tensor_parallel_size": 1,
            "device": "cpu" if cfg.use_cpu else "cuda",
        }
        width = cfg.shard_size * state.num_processes
        waves = (len(corpus) + width - 1) // width
        shard_count = min(len(corpus), waves * state.num_processes)
        keys = []
        model_ids = []
        turn_ends = {}
        generation_defaults = {}
        for ck, location in checkpoints(context, inputs):
            model_ids.append(ck)
            tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
            end_id = (
                chat_end_token(tokenizer)
                if any(not isinstance(item.prompt, str) for item in corpus)
                else None
            )
            turn_ends[ck] = end_id
            eos, defaults = checkpoint_decoding(location)
            generation_defaults[ck] = {"eos_token_ids": eos, **defaults}
            with ExitStack() as engines:
                generate = None
                for draw_config in draws(cfg.decoding):
                    profile, draw, _, _ = draw_config
                    for shard in range(shard_count):
                        start = shard * len(corpus) // shard_count
                        end = (shard + 1) * len(corpus) // shard_count
                        chunk = corpus[start:end]
                        key = digest(
                            encoded(
                                [
                                    ck,
                                    prompt_digest,
                                    asdict(cfg.decoding),
                                    cfg.max_new_tokens,
                                    cfg.seed,
                                    profile,
                                    draw,
                                    start,
                                    len(chunk),
                                    engine_spec,
                                    end_id,
                                    eos,
                                    defaults,
                                    cfg.shard_size,
                                ]
                            )
                        )
                        keys.append(key)
                        if (len(keys) - 1) % state.num_processes != state.process_index:
                            continue
                        cache = attempt.parents[1] / "prediction_cache" / key
                        path = cache / "items.jsonl"
                        receipt = cache / "receipt.json"
                        if (
                            receipt.is_file()
                            and path.exists()
                            and (saved := json.loads(receipt.read_bytes())).get("count")
                            == len(chunk)
                            and digest(path.read_bytes()) == saved["sha256"]
                        ):
                            continue
                        if generate is None:
                            generate = engines.enter_context(
                                open_engine(location, cfg, state)
                            )
                        generate_shard(
                            generate,
                            tokenizer,
                            chunk,
                            cfg,
                            draw_config,
                            (ck, eos, end_id, defaults),
                            cache,
                            attempt_id,
                        )
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Empty or duplicated prediction jobs")
        state.wait_for_everyone()
        counters = {"shards": len(keys)}
        if state.is_main_process:
            items_count = 0
            inventory = {}
            for key in keys:
                cache = attempt.parents[1] / "prediction_cache" / key
                receipt = json.loads((cache / "receipt.json").read_bytes())
                if digest((cache / "items.jsonl").read_bytes()) != receipt["sha256"]:
                    raise ValueError("Prediction shard failed integrity check")
                dest = out / (key + ".jsonl")
                if dest.exists():
                    if digest(dest.read_bytes()) != receipt["sha256"]:
                        raise ValueError(
                            "Published prediction shard failed integrity check"
                        )
                else:
                    os.link(cache / "items.jsonl", dest)
                inventory[key] = receipt
                items_count += receipt["count"]
            elapsed = monotonic() - started
            fresh = [s for s in inventory.values() if s["attempt_id"] == attempt_id]
            new_tokens = sum(s["output_tokens"] for s in fresh)
            new_rows = sum(s["count"] for s in fresh)
            performance = {
                "wall_seconds": elapsed,
                "newly_decoded_output_tokens": new_tokens,
                "reused_rows": items_count - new_rows,
                "requests_per_second": new_rows / elapsed,
                "output_tokens_per_second": new_tokens / elapsed,
            }
            counters.update(performance)
            write_json(
                out / "manifest.json",
                {
                    "engine": engine_spec,
                    **performance,
                    "output_tokens": sum(
                        s["output_tokens"] for s in inventory.values()
                    ),
                    "shards": inventory,
                    "rows": items_count,
                    "prompt_digest": prompt_digest,
                    "fewshot_seed": cfg.fewshot_seed,
                    "gpu_hours": elapsed * state.num_processes / 3600
                    if not cfg.use_cpu
                    else 0.0,
                    "models": model_ids,
                    "chat_end_token_ids": turn_ends,
                    "checkpoint_decoding": generation_defaults,
                    "draws": [[p, str(i)] for p, i, _, _ in draws(cfg.decoding)],
                },
            )
        return StageResult({"predictions": "predictions"}, counters)
