"""Durable checkpoint handoff on a shared POSIX filesystem, followed by manifest-last publication."""

import fcntl
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep

from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.models import local_inventory, tokenizer_asset
from meftune.artifacts.retention import retire
from meftune.artifacts.store import (
    ArtifactError,
    create_json,
    open_store,
    relative,
    sync_dir,
    write_json,
)


def selection(policy, step, interval, final):
    scheduled = bool(interval and step % interval == 0)

    def periodic(k):
        return bool(scheduled and k and (step // interval) % k == 0)

    hf, native = policy["hf"], policy["native"]
    export = (
        final
        or step in hf["pin_steps"]
        or periodic(hf["every_k_periodic_saves"])
        or (not scheduled and hf["include_unscheduled_saves"])
    )
    upload = (
        export
        or step in native["pin_steps"]
        or periodic(native["s3_every_k_periodic_saves"])
    )
    return {"export": export, "upload": upload, "final": final}


def native_components(folder, world):
    listing = [
        p.relative_to(folder).as_posix()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]
    ds_model = [p for p in listing if p.endswith("_model_states.pt")]
    ds_optim = [p for p in listing if p.endswith("_optim_states.pt")]
    if ds_optim and len(ds_optim) < world:
        raise ArtifactError("Incomplete distributed optimizer shard set")
    rng = (
        ["rng_state.pth"]
        if world == 1
        else [f"rng_state_{i}.pth" for i in range(world)]
    )
    weights = [
        p
        for p in listing
        if p.endswith(".safetensors")
        or p.startswith("pytorch_model")
        and p.endswith(".bin")
    ]
    components = {
        "model": ds_model or weights,
        "optimizer": ds_optim or ["optimizer.pt"],
        "scheduler": ["scheduler.pt"] if "scheduler.pt" in listing else ds_model,
        "trainer": ["trainer_state.json"],
        "cursor": ["trainer_state.json"],
        "rng": rng,
    }
    for name, entries in components.items():
        if not entries or any(
            p not in listing or not (folder / p).stat().st_size for p in entries
        ):
            raise ArtifactError(f"Incomplete native checkpoint: {name}")
    return components


def publish_directory(store, key, path, owner, *, managed_native=False):
    inventory = local_inventory(path, False)
    for entry in inventory:
        name = entry["path"]
        store.create_file(
            f"{key}/files/{name}", path / name, entry["size"], entry["sha256"]
        )
    doc = {"schema_version": 1, "kind": "model", "producer": owner, "files": inventory}
    if managed_native:
        doc["managed_native"] = True
    address = key + "/artifact.json"
    return asdict(
        ArtifactRef("model", store.location(address), create_json(store, address, doc))
    )


def portable_asset(name):
    return (
        tokenizer_asset(name)
        or name
        in {
            "generation_config.json",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        }
        or name.endswith(".safetensors")
        or (name.startswith("pytorch_model") and name.endswith(".bin"))
        or name.startswith("meftune/")
    )


class CheckpointQueue:
    def __init__(
        self, root, store_root, key, owner, policy, world, *, controller_owned=False, scratch=None
    ):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.store_root = str(store_root)
        self.key = relative(key)
        self.owner = owner
        self.policy = policy
        self.world = world
        self.controller_owned = controller_owned
        self.seals = Path(scratch) if scratch else self.root
        self.seals.mkdir(exist_ok=True, parents=True)
        self.stager = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-to-durable-storage")
            if self.seals != self.root else None
        )
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="checkpoint-publisher"
        )
        self.futures = []
        self.pending_bytes = []

    def publish(self, path):
        return await_publication(path) if self.controller_owned else publish_job(path)

    def enqueue(self, folder, step, interval, final):
        name = f"{step:012d}"
        durable = self.root / name
        target = durable if (durable / "job.json").exists() else self.seals / name
        size = 0
        if not target.exists():
            components = native_components(folder, self.world)
            size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            limit = self.policy.get("max_staged_bytes")
            if limit is not None and size > limit:
                raise ArtifactError(
                    f"Checkpoint requires {size} staging bytes, configured limit is {limit}"
                )
            self.pending_bytes = [(f, n) for f, n in self.pending_bytes if not f.done()]
            while (
                limit is not None
                and size + sum(n for _, n in self.pending_bytes) > limit
            ):
                oldest, _ = self.pending_bytes.pop(0)
                oldest.result()
            with TemporaryDirectory(dir=self.seals) as tmp:
                staged = Path(tmp) / "job"
                native = staged / "native"
                native.mkdir(parents=True)
                for file in folder.rglob("*"):
                    if file.is_file():
                        if file.is_symlink():
                            raise ArtifactError(
                                f"Unexpected checkpoint symlink {file.name}"
                            )
                        dest = native / file.relative_to(folder)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.link(file, dest)
                        with dest.open("rb") as f:
                            os.fsync(f.fileno())
                for directory in sorted(native.rglob("*"), reverse=True):
                    if directory.is_dir():
                        sync_dir(directory)
                sync_dir(native)
                write_json(
                    staged / "job.json",
                    {
                        "version": 1,
                        "step": step,
                        "owner": self.owner,
                        "store_root": self.store_root,
                        "key": self.key,
                        "components": components,
                        "native_keep": self.policy["native"].get("s3_keep_last"),
                        "pinned": step in self.policy["native"]["pin_steps"],
                        **selection(self.policy, step, interval, final),
                    },
                )
                staged.rename(target)
                sync_dir(self.seals)
        job = json.loads((target / "job.json").read_bytes())
        if job["owner"] != self.owner or job["final"] != final:
            raise ArtifactError("Conflicting save notification")
        staged = None
        if target != durable:
            staged = self.stager.submit(self.copy_to_durable, target, durable)

        def publish_when_ready():
            if staged is not None:
                staged.result()
            return self.publish(durable)

        future = self.pool.submit(publish_when_ready)
        self.futures.append(future)
        if size:
            self.pending_bytes.append((future, size))
        return staged

    @staticmethod
    def copy_to_durable(source, target):
        """Expose a complete EBS queue entry only after all bytes and metadata are durable."""
        started = monotonic()
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / "job"
                shutil.copytree(source, staged)
                for path in staged.rglob("*"):
                    if path.is_file():
                        with path.open("rb") as f:
                            os.fsync(f.fileno())
                for directory in sorted(staged.rglob("*"), reverse=True):
                    if directory.is_dir():
                        sync_dir(directory)
                write_json(staged / "staging.json", {"cpu_copy_seconds": monotonic() - started})
                sync_dir(staged)
                staged.rename(target)
                sync_dir(target.parent)
        if (target / "job.json").read_bytes() != (source / "job.json").read_bytes():
            raise ArtifactError("Durable staging directory belongs to a different checkpoint")
        shutil.rmtree(source)

    def finish(self):
        if self.stager is not None:
            self.stager.shutdown(wait=True)
        self.pool.shutdown(wait=True)
        for future in self.futures:
            future.result()
        if not self.controller_owned:
            rotate_native(self.root)
        return [
            self.publish(path)
            for path in sorted(self.root.iterdir())
            if (path / "job.json").exists()
        ]


def _publish_job(path):
    """Safe to replay from another CPU process after an interrupted upload."""
    with (path / "publisher.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (path / "committed.json").exists():
            result = json.loads((path / "committed.json").read_bytes())
            if (path / "native").is_dir():
                shutil.rmtree(path / "native")
            return result
        job = json.loads((path / "job.json").read_bytes())
        owner = job["owner"]
        step = job["step"]
        native = path / "native"
        inventory = local_inventory(native, False)
        checksums = {x["path"]: x["sha256"] for x in inventory}
        meta = {
            "schema_version": 1,
            **owner,
            "step": step,
            "components": job["components"],
            "sha256": {
                n: checksums[n] for items in job["components"].values() for n in items
            },
        }
        write_json(native / "meftune/checkpoint.json", meta)
        # Non-selected saves still provide atomically committed local recovery.
        store = open_store(
            job["store_root"] if job["upload"] else str(path / "local_store")
        )
        key = f"{job['key']}/{step:012d}"
        result = {
            "step": step,
            "final": job["final"],
            "native": publish_directory(
                store,
                key + "/native",
                native,
                owner,
                managed_native="native_keep" in job,
            ),
        }
        if job["export"]:
            with TemporaryDirectory(dir=path) as tmp:
                out = Path(tmp)
                for entry in inventory:
                    name = entry["path"]
                    if portable_asset(name) and name != "meftune/checkpoint.json":
                        dest = out / name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.link(native / name, dest)
                if not list(out.glob("*.safetensors")) and not list(
                    out.glob("pytorch_model*.bin")
                ):
                    from deepspeed.utils.zero_to_fp32 import (
                        convert_zero_checkpoint_to_fp32_state_dict,
                    )

                    convert_zero_checkpoint_to_fp32_state_dict(
                        str(native), str(out), safe_serialization=True
                    )
                if not (out / "config.json").is_file() or not list(
                    out.glob("*tokenizer*")
                ):
                    raise ArtifactError(
                        "Portable export requires model and tokenizer configs"
                    )
                write_json(
                    out / "meftune/lineage.json", {"parent": owner, "step": step}
                )
                result["model"] = publish_directory(store, key + "/hf", out, owner)
        write_json(path / "committed.json", result)
        # All required bytes now have immutable verified copies. Release the staging hardlinks.
        shutil.rmtree(native)
        return result


def rotate_native(queue):
    allocations = queue.parent.parent
    multi = allocations.name == "allocations" and queue.parent.name.isdigit()
    scope = allocations if multi else queue
    pattern = "*/checkpoint_jobs/*/committed.json" if multi else "*/committed.json"
    with (scope / "retention.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = []
        for receipt in scope.glob(pattern):
            folder = receipt.parent
            job = json.loads((folder / "job.json").read_bytes())
            if "native_keep" in job and not (folder / "native_retired.json").exists():
                rank = int(folder.parents[1].name) if multi else 0
                records.append((job["step"], rank, folder, job))
        records.sort(reverse=True)
        durable = [r for r in records if r[3]["upload"]]
        if not durable:
            return
        latest, _, _, current = durable[0]
        keep = current["native_keep"]
        if keep is not None and (type(keep) is not int or keep < 1):
            raise ArtifactError("native.s3_keep_last must be positive or null")
        protected = {r[2] for r in durable[:keep]}
        for step, _, folder, job in records:
            if folder in protected or job["pinned"] or job["final"] or step >= latest:
                continue
            result = json.loads((folder / "committed.json").read_bytes())
            ref = ArtifactRef(**result["native"])
            expected_store = open_store(
                job["store_root"] if job["upload"] else str(folder / "local_store")
            )
            expected_key = f"{job['key']}/{step:012d}/native/artifact.json"
            if ref.manifest != expected_store.location(expected_key):
                raise ArtifactError(
                    "Native archive path does not belong to its checkpoint job"
                )
            store, inventory = load_ref(ref)
            if inventory["producer"] != job["owner"]:
                raise ArtifactError("Native archive producer mismatch")
            if retire(store, inventory):
                write_json(
                    folder / "native_retired.json",
                    {
                        "manifest": ref.manifest,
                        "digest": ref.digest,
                        "superseded_by_step": latest,
                        "bytes": sum(f["size"] for f in inventory["files"]),
                    },
                )
                (folder / "native_deferred.json").unlink(missing_ok=True)
            elif inventory.get("managed_native"):
                write_json(
                    folder / "native_deferred.json", {"superseded_by_step": latest}
                )


def receipt_entry(path):
    entry = json.loads((path / "committed.json").read_bytes())
    retired = path / "native_retired.json"
    if retired.is_file():
        entry["native_retired"] = json.loads(retired.read_bytes())
    return entry


def publish_job(path):
    _publish_job(path)
    marker = path / "rotation_done.json"
    if not marker.exists():
        rotate_native(path.parent)
        write_json(marker, True)
    return receipt_entry(path)


def await_publication(path):
    while True:
        receipt = path / "committed.json"
        if receipt.is_file() and (path / "rotation_done.json").is_file():
            return receipt_entry(path)
        failure = path / "publication_error.json"
        if failure.is_file():
            raise ArtifactError(json.loads(failure.read_bytes())["error"])
        sleep(0.2)


@contextmanager
def controller_publisher(attempt, interval):
    """The Slurm observer owns this CPU thread. It can reattach to any sealed FSx job."""
    stop = Event()

    def serve():
        while True:
            for sealed in sorted(
                attempt.glob("allocations/*/checkpoint_jobs/*/job.json")
            ):
                job = sealed.parent
                if (job / "rotation_done.json").exists() or (
                    job / "publication_error.json"
                ).exists():
                    continue
                try:
                    publish_job(job)
                except Exception as exc:  # noqa: BLE001 - propagate remote publication failure
                    write_json(
                        job / "publication_error.json",
                        {"error": str(exc), "type": type(exc).__name__},
                    )
            deferred = next(
                attempt.glob("allocations/*/checkpoint_jobs/*/native_deferred.json"),
                None,
            )
            if deferred is not None:
                rotate_native(deferred.parents[1])
            if stop.wait(interval):
                return

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="head-publisher") as pool:
        service = pool.submit(serve)
        try:
            yield service
        finally:
            stop.set()
            service.result()
