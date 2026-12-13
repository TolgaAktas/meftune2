"""Closed file inventories and verified materialization for stage inputs."""

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from meftune.artifacts.retention import native_reader
from meftune.artifacts.store import ArtifactError, digest, measure, open_store, relative


@dataclass(frozen=True)
class ArtifactRef:
    kind: str
    manifest: str
    digest: str


def load_ref(ref: ArtifactRef):
    root, _, filename = ref.manifest.rpartition("/")
    if not filename:
        raise ArtifactError(f"Missing manifest filename: {ref.manifest}")
    store = open_store(root or ("/" if ref.manifest.startswith("/") else "."))
    data, _ = store.read_version(filename)
    if data is None or digest(data) != ref.digest:
        raise ArtifactError(f"Missing or mismatched manifest: {ref.manifest}")
    doc = json.loads(data)
    if doc.get("schema_version") != 1 or doc.get("kind") != ref.kind:
        raise ArtifactError(f"Unexpected artifact kind or version: {ref.manifest}")
    return store, doc


def materialize(ref: ArtifactRef, destination: Path):
    """Expose the directory only once every file in its inventory has verified."""
    store, doc = load_ref(ref)
    if not doc.get("files"):
        raise ArtifactError(f"Missing file inventory: {ref.manifest}")
    with native_reader(store, doc):
        copy_verified_files(store, doc["files"], destination, prefix="files/")


def copy_verified_files(store, inventory, destination: Path, *, prefix: str):
    """Atomically materialize a selected inventory from a local or remote store."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "files"
        for entry in inventory:
            name = relative(entry["path"])
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f, store.reader(prefix + name) as src:
                if measure(src, f) != (entry["size"], entry["sha256"]):
                    raise ArtifactError(f"Failed checksum verification: {store.location(prefix + name)}")
        staged.rename(destination)


def capture_outputs(workspace: Path, expected: dict, result):
    """Called by the worker after closing its writers. Preserve relative filenames."""
    if result.outputs.keys() != expected.keys():
        raise ArtifactError(f"Expected outputs {sorted(expected)}, got {sorted(result.outputs)}")
    outputs = {}
    for name, value in result.outputs.items():
        if isinstance(value, ArtifactRef):
            if value.kind != expected[name]:
                raise ArtifactError(f"Wrong artifact kind for {name}")
            load_ref(value)
            outputs[name] = {"ref": asdict(value)}
            continue
        directory = workspace / relative(value)
        if not directory.is_dir() or directory.resolve() != directory:
            raise ArtifactError(f"Expected an output directory inside the attempt workspace: {directory}")
        files = []
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ArtifactError(f"Expected regular output files: {path}")
            if path.is_file():
                with path.open("rb") as stream:
                    size, sha256 = measure(stream)
                files.append({"path": path.relative_to(directory).as_posix(), "size": size, "sha256": sha256})
        if not files:
            raise ArtifactError(f"Empty output inventory: {name}")
        outputs[name] = {"directory": value, "files": files}
    closed = {"outputs": outputs, "counters": result.counters}
    if result.public_files:
        closed["public_files"] = result.public_files
    return closed
