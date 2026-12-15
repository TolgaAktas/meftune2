"""Build a serializable run plan from declared capabilities without accessing artifacts."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from math import isfinite

from meftune.configuration.compose import ConfigError
from meftune.configuration.schema import (
    RL,
    SFT,
    Curation,
    DatasetConfig,
    ExperimentConfig,
    Inference,
    MixtureConfig,
    ModelConfig,
    Preparation,
    StageConfig,
)
from meftune.orchestration.contracts import STAGES


@dataclass(frozen=True)
class StageSpec:
    id: str
    kind: str
    dependencies: list[str]
    inputs: dict
    outputs: dict[str, str]
    resources: dict
    settings: dict


@dataclass(frozen=True)
class RunPlan:
    schema_version: int
    fingerprint: str
    run_root: str
    tracking: dict
    bindings: dict
    stages: list[StageSpec]
    artifact_root: str | None = None
    deployment: dict | None = None


def public_settings(value):
    """Keep credential values out of printed plans and their fingerprints."""
    if isinstance(value, list):
        return [public_settings(item) for item in value]
    if isinstance(value, dict):
        sensitive = {
            "token",
            "access_token",
            "use_auth_token",
            "hf_token",
            "api_key",
            "password",
            "secret_access_key",
            "aws_secret_access_key",
            "aws_session_token",
            "authorization",
        }
        return {
            key: "<redacted>" if key.lower() in sensitive else public_settings(item)
            for key, item in value.items()
        }
    return value


def resource_request(stage: StageConfig) -> dict:
    request = stage.resources
    path = f"stages.{stage.id}.resources"
    if not request.queue.strip() or request.nodes < 1:
        raise ConfigError(f"{path}: expected a queue and at least one node")
    roles = request.roles or {STAGES[stage.kind].role: request.nodes}
    if any(n <= 0 for n in roles.values()) or sum(roles.values()) != request.nodes:
        raise ConfigError(f"{path}.roles: positive role counts must sum to nodes")
    expected = {"learner", "rollout"} if isinstance(stage, RL) else {STAGES[stage.kind].role}
    if set(roles) != expected:
        raise ConfigError(f"{path}.roles: expected {sorted(expected)}")
    return {"queue": request.queue, "nodes": request.nodes, "roles": roles}


def validate_stage(stage: StageConfig, models: list[ModelConfig]) -> None:
    path = f"stages.{stage.id}"
    if isinstance(stage, Curation) and stage.workers < 1:
        raise ConfigError(f"{path}.workers: expected a positive worker count")
    for model in models:
        if stage.kind in {"sft", "rl", "infer"} and stage.kind not in model.supported_stages:
            raise ConfigError(f"{path}.inputs: model '{model.source}' does not support {stage.kind}")
    if isinstance(stage, SFT):
        if stage.checkpoints.get("final_eval_only"):
            opts = stage.sft_config
            if opts.get("save_strategy") != "no" or stage.convergence_every_steps or opts.get("eval_strategy", "no") != "no":
                raise ConfigError(f"{path}: final-evaluation-only tuning requires disabling periodic saves and evaluation")
            ds = opts.get("deepspeed") or {}
            if not isinstance(ds, dict) or ds.get("zero_optimization", {}).get("stage", 0) not in (0, 1, 2) or opts.get("fsdp"):
                raise ConfigError(f"{path}: temporary weights require replicated parameters (CPU, DDP or ZeRO 0–2)")
        keep = stage.checkpoints.get("native", {}).get("s3_keep_last")
        if keep is not None and (type(keep) is not int or keep < 1):
            raise ConfigError(f"{path}.checkpoints.native.s3_keep_last: expected a positive integer or null")
        objective = stage.objective
        if objective.num_views not in (1, 2):
            raise ConfigError(f"{path}.objective.num_views: expected 1 or 2")
        for key, val in (("noise.alpha", objective.noise.alpha), ("tying.weight", objective.tying.weight)):
            if not isfinite(val) or val < 0:
                raise ConfigError(f"{path}.objective.{key}: expected a nonnegative finite value")
        if objective.tying.weight and objective.num_views != 2:
            raise ConfigError(f"{path}.objective.tying.weight: a positive tie requires two views")
        if objective.noise.scheme not in {"none", "neftune", "fixed_reference"}:
            raise ConfigError(f"{path}.objective.noise.scheme: unsupported scheme")
        if objective.noise.scheme == "fixed_reference" and (objective.noise.reference_length or 0) < 1:
            raise ConfigError(f"{path}.objective.noise.reference_length: expected a positive value")
        ties = {"none", "raw_logit_l2", "centered_logit_l2", "centered_cosine", "jsd"}
        if objective.tying.loss not in ties or (objective.tying.weight and objective.tying.loss == "none"):
            raise ConfigError(f"{path}.objective.tying.loss: unsupported tie or inconsistent weight")
        selectors = {"all", "assistant", "prompt"}
        for field, region, choices in [
            ("supervision", objective.supervision, selectors),
            ("noise", objective.noise, selectors),
            ("tying", objective.tying, selectors | {"supervised_predictions"}),
        ]:
            if region.tokens not in choices:
                raise ConfigError(f"{path}.objective.{field}.tokens: unsupported token selector")
        limit = stage.sft_config.get("max_length")
        if limit is not None and (
            type(limit) is not int or limit <= 0 or any(limit > m.context_length for m in models)
        ):
            raise ConfigError(f"{path}.sft_config.max_length: invalid or beyond model context")
    if isinstance(stage, RL):
        if min(stage.max_prompt_length, stage.max_response_length) <= 0:
            raise ConfigError(f"{path}: max_prompt_length and max_response_length must be positive")
        required = stage.max_prompt_length + stage.max_response_length
        if min(stage.learner_context_length, stage.rollout_context_length) < required:
            raise ConfigError(
                f"{path}: learner_context_length and rollout_context_length must support {required} tokens"
            )
        if any(m.context_length < required for m in models):
            raise ConfigError(f"{path}.inputs.model: context must support {required} tokens")
    if isinstance(stage, Inference):
        if min(stage.max_new_tokens, stage.shard_size) < 1:
            raise ConfigError(f"{path}: max_new_tokens and shard_size must be positive")
        if stage.rank_timeout_seconds < 1:
            raise ConfigError(f"{path}.rank_timeout_seconds: expected a positive value")
        if stage.max_num_seqs < 1 or not 0 < stage.gpu_memory_utilization <= 1:
            raise ConfigError(f"{path}: invalid vLLM concurrency or GPU memory fraction")
        if stage.max_model_len is not None and stage.max_model_len <= stage.max_new_tokens:
            raise ConfigError(f"{path}.max_model_len: allow space for the prompt and generated tokens")
        greedy, sampled = stage.decoding.greedy, stage.decoding.sampled
        if not (greedy.enabled or sampled.enabled):
            raise ConfigError(f"{path}.decoding: enable a decoding profile")
        if greedy.enabled and greedy.draws_per_prompt != 1:
            raise ConfigError(f"{path}.decoding.greedy.draws_per_prompt: greedy decoding uses one draw")
        if sampled.enabled:
            if not sampled.temperatures or any(not isfinite(t) or t <= 0 for t in sampled.temperatures):
                raise ConfigError(f"{path}.decoding.sampled.temperatures: expected positive temperatures")
            if not 0 < sampled.top_p <= 1 or sampled.draws_per_prompt < 1:
                raise ConfigError(f"{path}.decoding.sampled: invalid top_p or draws_per_prompt")
            if any(k < 1 or k > sampled.draws_per_prompt for k in sampled.pass_at_k):
                raise ConfigError(f"{path}.decoding.sampled.pass_at_k: k must fit the number of draws")


def stage_outputs(stage: StageConfig, mixtures: list[MixtureConfig]) -> dict[str, str]:
    if stage.kind == "curate":
        outputs = {
            f"{dest}/{split}": f"{dest}_data"
            for mixture in mixtures
            for source in mixture.sources
            for dest in source.stages
            for split in source.split
        }
        outputs["report"] = "curation_report"
    elif isinstance(stage, Preparation):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stage.split):
            raise ConfigError(f"stages.{stage.id}.split: expected a split name")
        outputs = {stage.split: "prepared_sft"}
    else:
        outputs = dict(STAGES[stage.kind].outputs)
    if stage.outputs is not None and (
        len(stage.outputs) != len(outputs) or set(stage.outputs) != set(outputs)
    ):
        raise ConfigError(f"stages.{stage.id}.outputs: expected {sorted(outputs)}")
    return outputs


@dataclass(frozen=True)
class _Reference:
    kind: str
    producer: str | None = None
    model: ModelConfig | None = None
    mixture: MixtureConfig | None = None
    dataset: DatasetConfig | None = None


def external_bindings(config: ExperimentConfig) -> tuple[dict, dict[str, _Reference]]:
    components = {f"mixtures.{name}": mixture for name, mixture in config.mixtures.items()}
    components.update({f"models.{k}": v for k, v in config.models.items()})
    components.update({f"datasets.{k}": v for k, v in config.datasets.items()})
    if config.model is not None:
        components["model"] = config.model
    if config.panel is not None:
        components["panel"] = config.panel
    components.update({f"artifacts.{name}": artifact for name, artifact in config.artifacts.items()})

    bindings = {}
    available = {}
    for name, component in components.items():
        if isinstance(component, ModelConfig):
            ref = _Reference("model", model=component)
        elif isinstance(component, DatasetConfig):
            ref = _Reference("dataset", dataset=component)
        elif isinstance(component, MixtureConfig):
            ref = _Reference("mixture", mixture=component)
        else:
            if component.kind == "mixture" or not (
                component.kind and component.manifest and component.digest
            ):
                raise ConfigError(
                    f"{name}: expected a typed artifact with an immutable manifest and digest"
                )
            ref = _Reference(component.kind)
        available[f"config://{name}"] = ref
        bindings[name] = {"kind": ref.kind, "settings": public_settings(asdict(component))}
    return bindings, available


def resolve_inputs(stage: StageConfig, available: dict[str, _Reference]) -> list[_Reference]:
    ports = STAGES[stage.kind].inputs
    path = f"stages.{stage.id}.inputs"
    missing = {key for key, port in ports.items() if not port.optional} - stage.inputs.keys()
    extra = stage.inputs.keys() - ports.keys()
    if missing or extra:
        raise ConfigError(f"{path}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    resolved = []
    for key, value in stage.inputs.items():
        port = ports[key]
        uris = value if port.many and isinstance(value, list) else [value]
        if not uris:
            raise ConfigError(f"{path}.{key}: expected at least one binding")
        for uri in uris:
            if not isinstance(uri, str) or uri not in available:
                raise ConfigError(f"{path}.{key}: unknown binding or non-earlier output {uri!r}")
            ref = available[uri]
            if ref.kind not in port.kinds:
                raise ConfigError(f"{path}.{key}: {uri} has kind {ref.kind}, expected {port.kinds}")
            if stage.kind == "evaluate" and ref.dataset and "evaluate" not in ref.dataset.supported_stages:
                raise ConfigError(f"{path}.{key}: {uri} does not declare dataset evaluation")
            if (
                ref.producer is None
                and ref.model
                and ref.model.native
                and stage.kind in {"sft", "rl"}
                and stage.kind != ref.model.native.stage_kind
            ):
                raise ConfigError(f"{path}.{key}: native checkpoint stage kind must match {stage.kind}")
            resolved.append(ref)
    return resolved


def single_host_settings(deploy, stage, resources, settings):
    profile = deploy.ec2
    if profile is None or deploy.gpus_per_node != 8 or profile.effective_batch_examples < 1:
        raise ConfigError("ec2_single requires an eight-GPU hardware profile and a positive batch")
    if deploy.spot_queue_url:
        raise ConfigError("spot_queue_url belongs to the Slurm recovery backend")
    if isinstance(stage, RL):
        raise ConfigError("Single-host verl execution is not implemented")
    role = STAGES[stage.kind].role
    resources.update(nodes=1, roles={role: 1})
    if isinstance(stage, SFT):
        args = settings["sft_config"]
        micro = args.get("per_device_train_batch_size", 1)
        if args.get("use_cpu") or micro < 1:
            raise ConfigError("EC2 SFT requires a positive GPU microbatch")
        accum, remainder = divmod(profile.effective_batch_examples, deploy.gpus_per_node * micro)
        if remainder or accum < 1:
            raise ConfigError("Effective batch must be divisible by GPUs × per-device microbatch")
        args["gradient_accumulation_steps"] = accum
        ds = args.get("deepspeed")
        if not ds or not isinstance(ds, (dict, str)):
            raise ConfigError("EC2 SFT requires a DeepSpeed configuration")
        if isinstance(ds, dict):
            for key, expected in (
                ("train_batch_size", profile.effective_batch_examples),
                ("gradient_accumulation_steps", accum),
                ("train_micro_batch_size_per_gpu", micro),
            ):
                if ds.get(key, "auto") not in ("auto", expected):
                    raise ConfigError(f"DeepSpeed {key} conflicts with the EC2 effective batch")
        settings["attention_backend"] = profile.sft_attention
    if isinstance(stage, Inference):
        if settings.get("use_cpu"):
            raise ConfigError("EC2 inference uses all allocated GPUs")
        if profile.inference_attention:
            settings["attention_backend"] = profile.inference_attention


def build_plan(config: ExperimentConfig) -> RunPlan:
    bindings, available = external_bindings(config)
    ids = set()
    stages = []
    common = {f.name for f in fields(StageConfig)}
    for stage in config.stages:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", stage.id) or stage.id in ids:
            raise ConfigError(f"stages.{stage.id}.id: invalid or duplicate stage ID")
        ids.add(stage.id)
        refs = resolve_inputs(stage, available)
        dependencies = list(dict.fromkeys(ref.producer for ref in refs if ref.producer is not None))
        models = [ref.model for ref in refs if ref.model is not None]
        mixtures = [ref.mixture for ref in refs if ref.mixture is not None]
        if mixtures and "model" not in stage.inputs:
            needs_lengths = any(
                m.max_total_tokens is not None
                or m.max_tokens_per_sample is not None
                or any(src.max_tokens_per_sample is not None for src in m.sources)
                for m in mixtures
            )
            if needs_lengths:
                raise ConfigError(
                    f"stages.{stage.id}.inputs.model: token-based curation requires a tokenizer binding"
                )
        validate_stage(stage, models)
        outputs = stage_outputs(stage, mixtures)
        resources = resource_request(stage)
        settings = public_settings({k: v for k, v in asdict(stage).items() if k not in common})
        if isinstance(stage, SFT) and not config.tracking.enabled:
            settings["wandb_enabled"] = False
        if config.deployment.backend == "ec2_single":
            single_host_settings(config.deployment, stage, resources, settings)
        stages.append(
            StageSpec(stage.id, stage.kind, dependencies, stage.inputs, outputs, resources, settings)
        )
        for name, kind in outputs.items():
            origin = models[0] if models and kind in {"model", "checkpoint_index"} else None
            available[f"stage://{stage.id}/{name}"] = _Reference(kind, stage.id, model=origin)

    for fit in stages:
        if fit.kind == "sft" and fit.settings["checkpoints"].get("final_eval_only"):
            decoders = {s.id for s in stages if s.kind == "infer" and fit.id in s.dependencies}
            if not any(s.kind == "evaluate" and decoders.intersection(s.dependencies) for s in stages):
                raise ConfigError(f"{fit.id}: temporary tuning weights require downstream decoding and scoring")

    payload = {
        "schema_version": 1,
        "run_root": config.run_root,
        "tracking": {"project": config.tracking.project, "enabled": config.tracking.enabled, **config.tracking.labels()},
        "bindings": bindings,
        "stages": stages,
    }
    deployment = config.deployment
    if config.tracking.evaluation_training_workspaces:
        payload["tracking"]["evaluation_training_workspaces"] = config.tracking.evaluation_training_workspaces
    if deployment.backend not in {"local", "slurm", "ec2_single"}:
        raise ConfigError("deployment.backend: expected local, slurm or ec2_single")
    if deployment.backend == "ec2_single":
        if deployment.poll_seconds <= 0 or deployment.node_failure_retries < 0:
            raise ConfigError("Invalid EC2 polling interval or retry count")
        payload["deployment"] = asdict(deployment)
    if deployment.backend == "slurm":
        if not deployment.image_release or deployment.gpus_per_node < 1 or deployment.poll_seconds <= 0:
            raise ConfigError(
                "deployment: Slurm needs an image release, positive GPU count and poll interval"
            )
        if deployment.node_failure_retries < 0 or deployment.warning_grace_seconds < 0:
            raise ConfigError("deployment: retry count and warning grace must be nonnegative")
        payload["deployment"] = asdict(deployment)
        payload["deployment"].pop("ec2", None)
    if config.artifact_root is not None:
        payload["artifact_root"] = config.artifact_root
    encoded = json.dumps(
        {**payload, "stages": [asdict(s) for s in stages]},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return RunPlan(fingerprint=hashlib.sha256(encoded).hexdigest(), **payload)
