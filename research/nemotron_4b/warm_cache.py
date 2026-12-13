"""Install published tokenization artifacts into the ordinary shared prepare_sft cache."""

import fcntl
import json
import re
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from meftune.artifacts.manifest import ArtifactRef, load_ref, materialize
from meftune.artifacts.store import measure


def warm(bindings, run_root):
    cache = run_root.resolve() / ".cache" / "prepared_sft"
    cache.mkdir(parents=True, exist_ok=True)
    for raw in json.loads(bindings.read_bytes()).values():
        ref = ArtifactRef(**raw)
        if ref.kind != "prepared_sft":
            raise ValueError("Expected a prepared SFT artifact")
        with TemporaryDirectory(dir=cache) as tmp:
            incoming = Path(tmp) / "prepared"
            materialize(ref, incoming)
            key = json.loads((incoming / "preparation.json").read_bytes())["cache_key"]
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid preparation cache key")
            dest = cache / key
            with (cache / (key + ".lock")).open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if dest.exists():
                    _, manifest = load_ref(ref)
                    for item in manifest["files"]:
                        with (dest / item["path"]).open("rb") as stream:
                            if measure(stream) != (item["size"], item["sha256"]):
                                raise ValueError(f"Existing cache entry differs at {dest}")
                else:
                    incoming.rename(dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    warm(args.bindings, args.run_root)
