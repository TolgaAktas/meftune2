"""Resolve model locators on CPU and verify the capability required by the caller."""

import fcntl
import json
import re
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from meftune.artifacts.manifest import ArtifactRef, copy_verified_files, load_ref
from meftune.artifacts.retention import native_reader
from meftune.artifacts.store import (
    ArtifactError,
    LocalStore,
    digest,
    encoded,
    measure,
    open_store,
    relative,
    verify_file,
)
from meftune.configuration.schema import ModelConfig

TOKENIZER_ASSETS = (
    "config.json",
    "tokenizer*.json",
    "tokenizer.model",
    "vocab.*",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template*.jinja",
    "chat_templates/*",
    "additional_chat_templates/*",
    "*processor_config.json",
)
NATIVE = "meftune/checkpoint.json"


@dataclass(frozen=True)
class ResolvedModel:
    path: Path
    source: str
    revision: str | None
    digest: str
    intent: str
    capability: str
    # Identifies a native checkpoint. A portable branch uses source, revision and digest as its parent.
    checkpoint: dict | None


def tokenizer_asset(path):
    return any(fnmatchcase(path, pattern) for pattern in TOKENIZER_ASSETS)


def object_doc(path):
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError) as exc:
        raise ArtifactError(f"Missing or invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"Expected an object in {path}")
    return value


def verify_native(path, requirement, entries):
    if not (path / NATIVE).is_file():
        raise ArtifactError("Weights-only input cannot supply native checkpoint state")
    native = object_doc(path / NATIVE)
    if native.get("schema_version") != 1 or any(native.get(k) != v for k, v in asdict(requirement).items()):
        raise ArtifactError("Native checkpoint identity or compatibility digest mismatch")
    if type(native.get("step")) is not int or native["step"] < 0:
        raise ArtifactError("Invalid native checkpoint step")
    components = native.get("components", {})
    required = {"model", "optimizer", "scheduler", "rng", "cursor", "trainer"}
    if requirement.stage_kind == "rl":
        required.add("rollout")
    if not isinstance(components, dict) or required - components.keys():
        raise ArtifactError("Incomplete native checkpoint components")
    declared = set()
    for role, names in components.items():
        if not isinstance(names, list) or not names:
            raise ArtifactError(f"Missing native checkpoint component: {role}")
        for name in names:
            part = path / relative(name)
            if not part.is_file() or not part.stat().st_size or name == NATIVE:
                raise ArtifactError(f"Missing native checkpoint file for {role}: {name}")
            declared.add(name)
    checksums = native.get("sha256")
    if not isinstance(checksums, dict) or declared != checksums.keys():
        raise ArtifactError("Native checkpoint checksum inventory does not match its components")
    actual = {f["path"]: f["sha256"] for f in entries}
    for name, checksum in checksums.items():
        if actual.get(name) != checksum:
            raise ArtifactError(f"Native checkpoint checksum mismatch: {name}")
    return requirement.stage_kind + "_resume", native


def verify_portable(path, tokenizer_only):
    config = object_doc(path / "config.json")
    if not (config.get("model_type") or config.get("architectures")):
        raise ArtifactError("Missing HF architecture in config.json")
    object_doc(path / "tokenizer_config.json")
    if not (
        (path / "tokenizer.json").is_file()
        or (path / "tokenizer.model").is_file()
        or ((path / "vocab.json").is_file() and (path / "merges.txt").is_file())
    ):
        raise ArtifactError("Missing tokenizer vocabulary")
    if (path / "tokenizer.json").is_file():
        backend = object_doc(path / "tokenizer.json").get("model")
        if not isinstance(backend, dict) or not backend.get("type"):
            raise ArtifactError("Invalid tokenizer.json model")
    if tokenizer_only:
        return "tokenizer", None
    for weights in ("model.safetensors", "pytorch_model.bin"):
        index = path / (weights + ".index.json")
        if index.exists():
            mapping = object_doc(index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ArtifactError(f"Missing weight map in {index}")
            for shard in {relative(name) for name in mapping.values()}:
                file = path / shard
                if not file.is_file() or not file.stat().st_size:
                    raise ArtifactError(f"Missing model weight shard: {shard}")
            return "portable_model", None
        if (path / weights).is_file() and (path / weights).stat().st_size:
            return "portable_model", None
    raise ArtifactError(f"No portable model weights in {path}")


def local_inventory(path, tokenizer_only):
    entries = []
    for file in sorted(path.rglob("*")):
        name = file.relative_to(path)
        if any(part.startswith(".") for part in name.parts) or not file.is_file():
            continue
        if tokenizer_only and not tokenizer_asset(name.as_posix()):
            continue
        with file.open("rb") as stream:
            size, checksum = measure(stream)
        entries.append({"path": name.as_posix(), "size": size, "sha256": checksum})
    return entries


def cached_files(cache, store, entries, prefix):
    if not entries:
        raise ArtifactError("No files match the requested model capability")
    key = digest(encoded(entries))
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / key
    with (cache / (key + ".lock")).open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_dir():
            local = LocalStore(path)
            present = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
            if present != {entry["path"] for entry in entries}:
                raise ArtifactError(f"Cached model file inventory changed: {path}")
            for entry in entries:
                verify_file(local, entry["path"], entry["size"], entry["sha256"])
        else:
            copy_verified_files(store, entries, path, prefix=prefix)
    return path, key


def cache_model_artifact(ref, cache, *, tokenizer_only, require_native=False):
    if ref.kind != "model":
        raise ArtifactError(f"Expected a model artifact, got {ref.kind}")
    store, doc = load_ref(ref)
    entries = doc.get("files", [])
    if tokenizer_only:
        entries = [f for f in entries if tokenizer_asset(f["path"])]
    elif require_native and NATIVE not in {f["path"] for f in entries}:
        raise ArtifactError("Weights-only artifact cannot supply native checkpoint state")
    if doc.get("retention") == "until_evaluation":
        if not isinstance(store, LocalStore) or not entries:
            raise ArtifactError("Temporary evaluation weights require a local model inventory")
        for entry in entries:
            verify_file(store, "files/" + relative(entry["path"]), entry["size"], entry["sha256"])
        return store.root / "files", entries
    with native_reader(store, doc):
        path, _ = cached_files(cache, store, entries, "files/")
    return path, entries


def manifest_ref(location, checksum):
    if location.startswith("s3://") and not location.endswith(".json"):
        location = location.rstrip("/") + "/artifact.json"
    root, _, key = location.rpartition("/")
    if checksum is None:
        data, _ = open_store(root or ("/" if location.startswith("/") else ".")).read_version(key)
        if data is None:
            raise ArtifactError(f"Missing model manifest: {location}")
        checksum = digest(data)
    return ArtifactRef("model", location, checksum)


def hub_snapshot(settings, tokenizer_only):
    from huggingface_hub import HfApi, snapshot_download

    source = settings.source
    revision = settings.revision
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        if settings.local_files_only:
            revision = Path(snapshot_download(source, revision=revision, local_files_only=True)).name
        else:
            revision = HfApi().model_info(source, revision=revision).sha
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ArtifactError(f"Could not pin model revision for {source}")
    if settings.native is not None and not tokenizer_only:
        metadata = Path(
            snapshot_download(
                source,
                revision=revision,
                local_files_only=settings.local_files_only,
                allow_patterns=[NATIVE],
            )
        )
        object_doc(metadata / NATIVE)
    path = Path(
        snapshot_download(
            source,
            revision=revision,
            local_files_only=settings.local_files_only,
            allow_patterns=list(TOKENIZER_ASSETS) if tokenizer_only else None,
        )
    )
    return path, revision


def resolve_model(
    settings: ModelConfig, cache: Path, *, tokenizer_only=False, artifact: ArtifactRef | None = None
):
    """A tokenizer-only acquisition skips weights. The snapshot digest identifies the selected inputs."""
    if settings.intent not in {"initialize", "branch", "resume"} or (
        settings.intent == "resume" and settings.native is None
    ):
        raise ArtifactError("Exact resume requires native checkpoint identity and state")
    if settings.native is not None and settings.intent == "initialize":
        raise ArtifactError("Native state requires resume or branch intent")
    source = settings.source
    local = Path(source).expanduser()
    revision = None
    if local.is_dir() and (local / "artifact.json").is_file() and not (local / "config.json").is_file():
        local = local / "artifact.json"
    if artifact is None and (source.startswith("s3://") or local.is_file()):
        artifact = manifest_ref(
            source if source.startswith("s3://") else str(local.resolve()), settings.manifest_digest
        )
    if artifact is not None:
        if settings.manifest_digest and settings.manifest_digest != artifact.digest:
            raise ArtifactError("Expected a model artifact with the configured digest")
        path, entries = cache_model_artifact(
            artifact, cache, tokenizer_only=tokenizer_only, require_native=settings.native is not None
        )
        identity, source = artifact.digest, artifact.manifest
    elif settings.manifest_digest is not None:
        raise ArtifactError("A manifest digest requires an artifact manifest")
    elif local.is_dir():
        if cache.resolve().is_relative_to(local.resolve()):
            raise ArtifactError("Place the model cache outside the source directory")
        if settings.native and not tokenizer_only and not (local / NATIVE).is_file():
            raise ArtifactError("Weights-only input cannot supply native checkpoint state")
        entries = local_inventory(local, tokenizer_only)
        path, identity = cached_files(cache, LocalStore(local), entries, "")
        source = str(local.resolve())
    else:
        if source.startswith(("/", ".", "~")):
            raise ArtifactError(f"Missing local model: {source}")
        path, revision = hub_snapshot(settings, tokenizer_only)
        entries = local_inventory(path, tokenizer_only)
        identity = digest(encoded(entries))
    if settings.native is not None and not tokenizer_only:
        capability, native = verify_native(path, settings.native, entries)
    else:
        capability, native = verify_portable(path, tokenizer_only)
    return ResolvedModel(path, source, revision, identity, settings.intent, capability, native)
