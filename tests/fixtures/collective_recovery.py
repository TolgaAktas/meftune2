"""Exercise allocation-wide restart with a real Gloo collective in flight."""

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep

import torch
import torch.distributed as dist

from meftune.artifacts.checkpoints import CheckpointQueue
from meftune.artifacts.manifest import ArtifactRef, materialize
from meftune.artifacts.store import write_json
from meftune.configuration.compose import compose_experiment
from meftune.infrastructure.interruptions import recovery_checkpoint


def run(rank, root, mode):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method="file://" + str(root / f"rendezvous-{mode}"),
        timeout=timedelta(seconds=30),
    )
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(50 + rank)
    weight = torch.nn.Parameter(torch.tensor([1.25]))
    optimizer = torch.optim.SGD([weight], lr=0.2, momentum=0.7)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    cursor = 0
    if mode == "resume":
        entry = recovery_checkpoint(root, 1)
        assert entry["step"] == 1
        folder = root / f"restored-{rank}"
        materialize(ArtifactRef(**entry["native"]), folder)
        weight.data.copy_(torch.load(folder / "pytorch_model.bin"))
        optimizer.load_state_dict(torch.load(folder / "optimizer.pt"))
        scheduler.load_state_dict(torch.load(folder / "scheduler.pt"))
        torch.set_rng_state(torch.load(folder / f"rng_state_{rank}.pth"))
        cursor = json.loads((folder / "trainer_state.json").read_bytes())["cursor"]
    for step in range(cursor, 2):
        sample = world * step + rank
        optimizer.zero_grad()
        (weight * torch.rand(1) - sample).square().backward()
        if step == 1 and mode == "interrupt":
            pending = root / "allocations/0/checkpoint_jobs/000000000002"
            if rank == 0:
                pending.mkdir()
                (pending / "partial-shard").touch()
                collective = dist.all_reduce(weight.grad, async_op=True)
                (pending / "collective-entered").touch()
                collective.wait()
                raise RuntimeError("Interrupted collective unexpectedly finished")
            deadline = monotonic() + 20
            while not (pending / "collective-entered").exists():
                if monotonic() > deadline:
                    raise RuntimeError("Rank zero did not start the collective")
                sleep(0.01)
            os._exit(9)
        dist.all_reduce(weight.grad)
        weight.grad.div_(world)
        optimizer.step()
        scheduler.step()
        if mode == "interrupt" and step == 0:
            folder = root / "allocations/0/training/checkpoint-1"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(torch.get_rng_state(), folder / f"rng_state_{rank}.pth")
            dist.barrier()
            if rank == 0:
                torch.save(weight.detach(), folder / "pytorch_model.bin")
                torch.save(optimizer.state_dict(), folder / "optimizer.pt")
                torch.save(scheduler.state_dict(), folder / "scheduler.pt")
                write_json(folder / "trainer_state.json", {"cursor": step + 1})
                policy = compose_experiment("sft_only").stages[-1].checkpoints
                queue = CheckpointQueue(
                    root / "allocations/0/checkpoint_jobs",
                    root / "store",
                    "fit/a",
                    {"run_id": "drill"},
                    policy,
                    world,
                )
                queue.enqueue(folder, step + 1, 1, False)
                queue.finish()
            dist.barrier()
        if step == 1:
            write_json(
                root / mode / f"rank-{rank}.json",
                {
                    "sample": sample,
                    "weight": weight.item(),
                    "rng": torch.rand(1).item(),
                    "lr": scheduler.get_last_lr(),
                    "momentum": optimizer.state[weight]["momentum_buffer"].item(),
                },
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.spawn(run, (Path(sys.argv[1]), sys.argv[2]), nprocs=2)
