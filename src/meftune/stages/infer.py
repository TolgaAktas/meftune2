"""Independent checkpoint decoding with restartable, checksummed prediction shards."""

import json
from dataclasses import asdict
from pathlib import Path

from hydra.utils import get_class

from meftune.artifacts.manifest import ArtifactRef
from meftune.artifacts.models import cache_model_artifact
from meftune.artifacts.store import digest, encoded, write_bytes, write_json
from meftune.configuration.compose import adapter
from meftune.configuration.schema import ModelConfig
from meftune.orchestration.contracts import StageResult
from meftune.stages.tasks import load_tasks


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


def decode(model, tokenizer, item, temp, top_p, seed, maximum, chat_end_id=None):
    import torch

    if isinstance(item.prompt, str):
        ids = tokenizer(
            item.prompt, return_tensors="pt", add_special_tokens=False
        ).input_ids
    else:
        ids = tokenizer.apply_chat_template(
            item.prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).input_ids
    ids = ids.to(model.device)
    gen = {
        "do_sample": bool(temp),
        "max_new_tokens": maximum,
        "pad_token_id": tokenizer.pad_token_id,
    }
    eos = model.generation_config.eos_token_id
    stop_ids = eos if isinstance(eos, list) else [] if eos is None else [eos]
    if not isinstance(item.prompt, str) and chat_end_id is not None:
        stop_ids = list(dict.fromkeys([*stop_ids, chat_end_id]))
        gen["eos_token_id"] = stop_ids
    if temp:
        gen.update(temperature=temp, top_p=top_p)
    if item.stop:
        gen.update(stop_strings=item.stop, tokenizer=tokenizer)
    torch.manual_seed(seed)
    with torch.inference_mode():
        sequence = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), **gen
        )
    tokens = sequence[0, ids.size(-1) :].tolist()
    output = tokenizer.decode(tokens, skip_special_tokens=True)
    reasons = [output.index(stop) for stop in item.stop if stop and stop in output]
    if reasons:
        output = output[: min(reasons)]
    stopped = bool(reasons or tokens and tokens[-1] in stop_ids)
    return {
        "completion": output,
        "input_tokens": ids.numel(),
        "output_tokens": len(tokens),
        "finish_reason": "stop"
        if stopped
        else "length"
        if len(tokens) == maximum
        else "stop",
    }


class Infer:
    def run(self, context, inputs):
        from time import monotonic

        import torch
        from accelerate import PartialState
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        started = monotonic()
        cfg = context.stage
        state = PartialState(cpu=cfg.use_cpu)
        work = Path(context.workspace)
        attempt = Path(getattr(context, "allocation_attempt", None) or work)
        out = work / "predictions"
        out.mkdir(exist_ok=True)
        items, _ = load_tasks(context, inputs, cfg.fewshot_seed)
        corpus = list(items.values())
        prompt_digest = digest(encoded([(x.key, x.prompt, x.stop) for x in corpus]))
        keys = []
        model_ids = []
        turn_ends = {}
        for ck, location in checkpoints(context, inputs):
            model_ids.append(ck)
            tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
            end_id = (
                chat_end_token(tokenizer)
                if any(not isinstance(item.prompt, str) for item in corpus)
                else None
            )
            turn_ends[ck] = end_id
            config = AutoConfig.from_pretrained(location, local_files_only=True)
            cls = (
                AutoModelForImageTextToText
                if getattr(config, "vision_config", None) is not None
                else AutoModelForCausalLM
            )
            model = None
            for profile, draw, temp, top_p in draws(cfg.decoding):
                for start in range(0, len(corpus), cfg.shard_size):
                    chunk = corpus[start : start + cfg.shard_size]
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
                                cfg.attention_backend,
                                *([cfg.dtype] if cfg.dtype != "auto" else []),
                                *(["chat_turn_end_v1", end_id] if end_id is not None else []),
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
                        and digest(path.read_bytes())
                        == json.loads(receipt.read_bytes())["sha256"]
                    ):
                        continue
                    if model is None:
                        model = (
                            cls.from_pretrained(
                                location,
                                attn_implementation=cfg.attention_backend,
                                dtype=cfg.dtype,
                                local_files_only=True,
                            )
                            .to(state.device)
                            .eval()
                        )
                    records = []
                    for item in chunk:
                        seed = int(
                            digest(encoded([cfg.seed, item.key, profile, draw]))[:15],
                            16,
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
                                **decode(
                                    model,
                                    tokenizer,
                                    item,
                                    temp,
                                    top_p,
                                    seed,
                                    cfg.max_new_tokens,
                                    end_id,
                                ),
                            }
                        )
                    payload = b"".join(encoded(r) + b"\n" for r in records)
                    write_bytes(path, payload)
                    write_json(
                        receipt, {"sha256": digest(payload), "count": len(records)}
                    )
            del model
            if state.device.type == "cuda":
                torch.cuda.empty_cache()
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Empty or duplicated prediction jobs")
        state.wait_for_everyone()
        if state.is_main_process:
            import os

            items_count = 0
            inventory = {}
            for key in keys:
                cache = attempt.parents[1] / "prediction_cache" / key
                receipt = json.loads((cache / "receipt.json").read_bytes())
                if digest((cache / "items.jsonl").read_bytes()) != receipt["sha256"]:
                    raise ValueError("Prediction shard failed integrity check")
                os.link(cache / "items.jsonl", out / (key + ".jsonl"))
                inventory[key] = receipt
                items_count += receipt["count"]
            write_json(
                out / "manifest.json",
                {
                    "shards": inventory,
                    "rows": items_count,
                    "prompt_digest": prompt_digest,
                    "fewshot_seed": cfg.fewshot_seed,
                    "gpu_hours": (monotonic() - started) * state.num_processes / 3600
                    if state.device.type == "cuda"
                    else 0.0,
                    "models": model_ids,
                    "chat_end_token_ids": turn_ends,
                    "draws": [[p, str(i)] for p, i, _, _ in draws(cfg.decoding)],
                },
            )
        return StageResult({"predictions": "predictions"}, {"shards": len(keys)})
