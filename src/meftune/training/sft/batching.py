"""Arrange complete examples of similar length into optimizer updates."""
from random import Random


def length_bucket_order(lengths, global_batch, updates, seed):
    if global_batch < 1 or updates < 1:
        raise ValueError("Expected positive global batch and bucket window in updates")
    rng = Random(seed)
    window = global_batch * updates
    order = []
    for offset in range(0, len(lengths), window):
        ids = sorted(range(offset, min(offset + window, len(lengths))), key=lengths.__getitem__)
        groups = [ids[i:i + global_batch] for i in range(0, len(ids), global_batch)]
        tail = groups.pop() if len(groups[-1]) < global_batch else []
        rng.shuffle(groups)
        for group in groups:
            order.extend(group)
        order.extend(tail)
    return order


class ExactTailBatches:
    """Feed Accelerate one batch per rank, including the final short update."""
    def __init__(self, sampler, micro, world):
        self.sampler = sampler
        self.batch_size = micro
        self.world = world
        self.drop_last = False

    def __len__(self):
        full = self.batch_size * self.world
        return ((len(self.sampler) + full - 1) // full) * self.world

    def __iter__(self):
        from itertools import islice

        ids = iter(self.sampler)
        full = self.batch_size * self.world
        steps, tail = divmod(len(self.sampler), full)
        # Borrow from the preceding wave if the tail would leave a rank empty.
        borrow = self.world - tail if 0 < tail < self.world else 0
        for step in range(steps + bool(tail)):
            size = full
            if step == steps:
                size = tail + borrow
            elif step == steps - 1:
                size = full - borrow
            small, extra = divmod(size, self.world)
            for rank in range(self.world):
                count = small + (rank >= self.world - extra)
                yield list(islice(ids, count))
