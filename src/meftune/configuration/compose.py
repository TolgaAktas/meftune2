"""Compose Hydra groups in the parent scope, then discard their private import aliases."""

import re
from dataclasses import fields
from importlib.resources import files
from math import isclose, isfinite
from pathlib import Path
from typing import TypeVar

from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from hydra.utils import get_class
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from meftune.configuration.schema import (
    DatasetConfig,
    ExperimentConfig,
    MixtureConfig,
    ModelConfig,
)
from meftune.orchestration.contracts import STAGES


class ConfigError(ValueError):
    pass


T = TypeVar("T")


def typed(schema: type[T], value, path: str) -> T:
    try:
        node = OmegaConf.merge(OmegaConf.structured(schema), value)
        return OmegaConf.to_object(node)
    except OmegaConfBaseException as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def adapter(value, base: type[T], path: str) -> T:
    target = value.get("_target_") if isinstance(value, dict) else None
    if not isinstance(target, str):
        raise ConfigError(f"{path}._target_: expected a class path")
    try:
        schema = get_class(target).settings_type
    except (ImportError, AttributeError, ValueError) as exc:
        raise ConfigError(f"{path}._target_: cannot resolve adapter {target}") from exc
    if not isinstance(schema, type) or not issubclass(schema, base):
        raise ConfigError(f"{path}._target_: expected an adapter with {base.__name__} settings")
    settings = typed(schema, value, path)
    if isinstance(settings, ModelConfig) and (not settings.source.strip() or settings.context_length < 1):
        raise ConfigError(f"{path}: model.source must be nonempty and context_length positive")
    if isinstance(settings, ModelConfig):
        if settings.intent not in {"initialize", "branch", "resume"}:
            raise ConfigError(f"{path}.intent: expected initialize, branch or resume")
        if settings.intent == "resume" and settings.native is None:
            raise ConfigError(f"{path}.native: exact resume requires a native checkpoint identity")
        if settings.native is not None:
            native = settings.native
            if (
                settings.intent == "initialize"
                or native.stage_kind not in {"sft", "rl"}
                or not native.run_id
                or not native.stage_id
                or not re.fullmatch(r"[a-f0-9]{64}", native.compatibility_digest)
            ):
                raise ConfigError(f"{path}.native: expected compatible SFT or RL parent and SHA-256")
        if settings.manifest_digest is not None and not re.fullmatch(
            r"[a-f0-9]{64}", settings.manifest_digest
        ):
            raise ConfigError(f"{path}.manifest_digest: expected SHA-256")
    return settings


def mixture(raw, path: str) -> MixtureConfig:
    if not isinstance(raw, dict) or not isinstance(raw.get("members"), dict):
        raise ConfigError(f"{path}.members: expected dataset bindings")
    members = {
        name: adapter(value, DatasetConfig, f"{path}.members.{name}")
        for name, value in raw["members"].items()
    }
    # A scalar destination and a one-element destination list have the same meaning.
    if not isinstance(raw.get("sources"), list):
        raise ConfigError(f"{path}.sources: expected a list of source mappings")
    for i, source in enumerate(raw["sources"]):
        if not isinstance(source, dict):
            raise ConfigError(f"{path}.sources[{i}]: expected a source mapping")
        for key in ("split", "stages"):
            if isinstance(source.get(key), str):
                source[key] = [source[key]]
    result = typed(MixtureConfig, {**raw, "members": members}, path)
    if result.sampling.unit != "examples" or result.sampling.replacement:
        raise ConfigError(f"{path}.sampling: expected examples sampled without replacement")
    if not result.sources:
        raise ConfigError(f"{path}.sources: select at least one source")
    for i, source in enumerate(result.sources):
        where = f"{path}.sources[{i}]"
        if source.member not in members:
            raise ConfigError(f"{where}.member: unknown dataset '{source.member}'")
        if not isfinite(source.weight) or source.weight <= 0:
            raise ConfigError(f"{where}.weight: expected a positive finite number")
        for names, ratios, key, ratio_key in (
            (source.stages, source.stage_ratios, "stages", "stage_ratios"),
            (source.split, source.split_ratios, "split", "split_ratios"),
        ):
            if (
                not names
                or len(set(names)) != len(names)
                or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names)
            ):
                raise ConfigError(f"{where}.{key}: expected unique destination names")
            if ratios is None and len(names) == 1:
                continue
            if (
                ratios is None
                or len(ratios) != len(names)
                or any(not isfinite(r) or r <= 0 for r in ratios)
                or not isclose(sum(ratios), 1)
            ):
                raise ConfigError(
                    f"{where}.{ratio_key}: supply one positive ratio per destination, summing to 1"
                )
        if not set(source.stages) <= set(members[source.member].supported_stages):
            raise ConfigError(f"{where}.stages: unsupported by {source.member}")
        if source.max_tokens_per_sample is not None and source.max_tokens_per_sample <= 0:
            raise ConfigError(f"{where}.max_tokens_per_sample: expected a positive limit")
    for key in ("max_tokens_per_sample", "max_samples", "max_total_tokens"):
        limit = getattr(result, key)
        if limit is not None and limit <= 0:
            raise ConfigError(f"{path}.{key}: expected a positive limit")
    return result


def compose_experiment(name: str, overrides=(), config_dir: Path | None = None) -> ExperimentConfig:
    directory = config_dir if config_dir is not None else Path(str(files("meftune.configs")))
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(directory.resolve())):
            cfg = compose(config_name=f"experiments/{name}", overrides=list(overrides))
        # Resolve each public value while it can still refer to the private stage presets.
        raw = {}
        for key in cfg:
            if key.startswith("_"):
                continue
            val = cfg[key]
            raw[key] = (
                OmegaConf.to_container(val, resolve=True, throw_on_missing=True)
                if OmegaConf.is_config(val)
                else val
            )
    except (HydraException, OmegaConfBaseException) as exc:
        raise ConfigError(f"experiments/{name}: {exc}") from exc

    unknown = raw.keys() - {f.name for f in fields(ExperimentConfig)}
    if unknown:
        raise ConfigError(f"experiments/{name}: unknown fields {sorted(unknown)}")
    for key, schema in (("model", ModelConfig), ("panel", DatasetConfig)):
        if raw.get(key) is not None:
            raw[key] = adapter(raw[key], schema, key)
    for group, schema in (("models", ModelConfig), ("datasets", DatasetConfig)):
        entries = raw.get(group, {})
        if not isinstance(entries, dict):
            raise ConfigError(f"{group}: expected named component bindings")
        raw[group] = {k: adapter(v, schema, f"{group}.{k}") for k, v in entries.items()}
    if not isinstance(raw.get("mixtures", {}), dict):
        raise ConfigError("mixtures: expected named mixture bindings")
    raw["mixtures"] = {k: mixture(v, f"mixtures.{k}") for k, v in raw.get("mixtures", {}).items()}
    if not isinstance(raw.get("stages"), list) or not raw["stages"]:
        raise ConfigError("stages: expected a nonempty ordered list")
    stages = []
    for i, value in enumerate(raw["stages"]):
        path = f"stages[{i}]"
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("kind"), str)
            or value["kind"] not in STAGES
        ):
            raise ConfigError(f"{path}.kind: expected a registered stage kind")
        stages.append(typed(STAGES[value["kind"]].schema, value, path))
    return typed(ExperimentConfig, {**raw, "stages": stages}, f"experiments/{name}")
