import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def metric_worker(rank, tmp):
    import torch
    import torch.distributed as dist

    from meftune.training.sft.metrics import Metrics

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method="file://" + str(Path(tmp) / "rendezvous"),
    )

    def reduce(x, reduction):
        result = x.clone()
        dist.all_reduce(result)
        return result

    trainer = SimpleNamespace(
        is_world_process_zero=lambda: rank == 0,
        model=SimpleNamespace(training=True),
        accelerator=SimpleNamespace(reduce=reduce),
    )
    try:
        meter = Metrics(trainer, SimpleNamespace(workspace=tmp), "meftune2", False)
        ce, tie = (1, 0) if rank == 0 else (3, 4)
        inputs = {
            "targets": torch.tensor([0] * ce + [-100] * (4 - ce)),
            "tie_mask": torch.arange(4) < tie,
            "noise_mask": torch.ones(4, dtype=torch.bool),
            "attention_mask": torch.ones(4, dtype=torch.bool),
        }
        meter.add(
            torch.tensor([2.0 * ce, 0.5 * tie, ce if rank else 0, ce, 1.0, 4.0]),
            inputs,
            2,
        )
        meter.emit(7)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(find_spec("torch"), "install meftune[sft]")
class MetricsTests(unittest.TestCase):
    def test_one_writer_with_uneven_replica_counts(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as tmp:
            mp.spawn(metric_worker, args=(tmp,), nprocs=2)
            records = (Path(tmp) / "metrics/training.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            row = json.loads(records[0])
            self.assertEqual(
                (row["ce"], row["tie"], row["token_accuracy"], row["entropy_nats"]),
                (2.0, 0.5, 0.75, 1.0),
            )
            self.assertEqual(
                (row["input_tokens"], row["physical_tokens"], row["step"]), (8, 16, 7)
            )
