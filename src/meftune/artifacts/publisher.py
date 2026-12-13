"""Fence stage attempts, seal their inventories, then publish the public stage manifest."""

import json
from dataclasses import asdict
from pathlib import Path

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.store import (
    ArtifactError,
    Conflict,
    create_json,
    digest,
    encoded,
    relative,
)


class StagePublisher:
    def __init__(self, store, stage_key):
        self.store = store
        self.stage_key = relative(stage_key)
        self.head = f"{self.stage_key}/publication.json"
        self.manifest = f"{self.stage_key}/output/manifest.json"

    def _state(self):
        data, version = self.store.read_version(self.head)
        return (json.loads(data) if data is not None else {}, version)

    def begin(self, fence, previous=None):
        state, version = self._state()
        if state.get("fence") == fence:
            return
        if "sealed" in state or state.get("fence") != previous:
            raise Conflict(f"Attempt no longer owns {self.stage_key}")
        self.store.cas(self.head, encoded({"fence": fence}), version)

    def _finish(self, manifest):
        for name, entry in manifest.get("public_files", {}).items():
            self.store.publish_copy(
                entry["source"], f"{self.stage_key}/output/{name}", entry["size"], entry["sha256"]
            )
        checksum = create_json(self.store, self.manifest, manifest)
        return ArtifactRef("stage", self.store.location(self.manifest), checksum)

    def recover(self, fence):
        state, _ = self._state()
        if state.get("fence") != fence:
            raise Conflict(f"Expired attempt for {self.stage_key}")
        if "sealed" in state:
            return self._finish(state["sealed"])
        return None

    def publish(self, identity, workspace: Path, expected, result):
        """Repeated calls with the same closed result converge, including after a lost CAS reply."""
        fence = identity["fence"]
        state, version = self._state()
        if state.get("fence") != fence:
            raise Conflict(f"Expired attempt for {self.stage_key}")
        if result["outputs"].keys() != expected.keys():
            raise ArtifactError(f"Missing or undeclared output in {self.stage_key}")
        result_digest = digest(encoded(result))
        if "sealed" in state:
            if state["sealed"]["result_digest"] != result_digest or state["sealed"]["producer"] != identity:
                raise Conflict(f"Conflicting replay for {self.stage_key}")
            return self._finish(state["sealed"])

        refs = {}
        payloads = {}
        for name, inventory in result["outputs"].items():
            if "ref" in inventory:
                ref = ArtifactRef(**inventory["ref"])
                if ref.kind != expected[name]:
                    raise ArtifactError(f"Wrong kind for output {name}")
                load_ref(ref)
            else:
                prefix = f"{self.stage_key}/output/artifacts/{relative(fence)}/{relative(name)}"
                directory = workspace / relative(inventory["directory"])
                if not inventory["files"]:
                    raise ArtifactError(f"Missing file inventory for {name}")
                seen = set()
                for entry in inventory["files"]:
                    path = relative(entry["path"])
                    source = directory / path
                    if path in seen or source.resolve() != source or not source.is_file():
                        raise ArtifactError(f"Invalid closed file: {source}")
                    seen.add(path)
                    self.store.create_file(f"{prefix}/files/{path}", source, entry["size"], entry["sha256"])
                    payloads[name, path] = {
                        "source": f"{prefix}/files/{path}",
                        "size": entry["size"],
                        "sha256": entry["sha256"],
                    }
                artifact = {
                    "schema_version": 1,
                    "kind": expected[name],
                    "key": name,
                    "producer": identity,
                    "files": inventory["files"],
                }
                key = prefix + "/artifact.json"
                ref = ArtifactRef(
                    expected[name], self.store.location(key), create_json(self.store, key, artifact)
                )
            refs[name] = asdict(ref)

        manifest = {
            "schema_version": 1,
            "kind": "stage",
            "producer": identity,
            "result_digest": result_digest,
            "outputs": refs,
            "counters": result["counters"],
        }
        if result.get("public_files"):
            public = {}
            for name, address in result["public_files"].items():
                parts = relative(name).split("/")
                if parts[0] in {"artifacts", "manifest.json", "manifest.json.lock"}:
                    raise ArtifactError(f"Reserved public output path: {name}")
                if any("/".join(parts[:i]) in result["public_files"] for i in range(1, len(parts))):
                    raise ArtifactError("A public output path is also a directory")
                if (
                    not isinstance(address, (list, tuple))
                    or len(address) != 2
                    or tuple(address) not in payloads
                ):
                    raise ArtifactError(f"No closed payload for public output {name}")
                public[name] = payloads[tuple(address)]
            manifest["public_files"] = public
        try:
            self.store.cas(self.head, encoded({"fence": fence, "sealed": manifest}), version)
        except Conflict:
            if self._state()[0].get("sealed") != manifest:
                raise
        return self._finish(manifest)
