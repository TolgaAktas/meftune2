import unittest
from importlib.util import find_spec

from meftune.training.sft.batching import length_bucket_order


class LengthBucketTests(unittest.TestCase):
    def test_update_boundaries_repeat_and_stable_sample_identity(self):
        lengths = [4, 1, 3, 2, 14, 2, 7, 4, 1, 16, 3, 2, 6]
        order = length_bucket_order(lengths, 3, 2, 17)
        self.assertEqual(order, length_bucket_order(lengths, 3, 2, 17))
        self.assertEqual(sorted(order), list(range(len(lengths))))
        self.assertEqual(set(order[:6]), set(range(6)))
        self.assertEqual(set(order[6:12]), set(range(6,12)))
        self.assertEqual(order[-1],12)
        for start in range(0,12,3):
            group = [lengths[i] for i in order[start:start+3]]
            self.assertEqual(group, sorted(group))
        self.assertEqual(length_bucket_order([], 3, 2, 17), [])

    @unittest.skipUnless(find_spec("accelerate"), "install meftune[sft]")
    def test_all_ranks_take_equal_steps_with_every_real_row_once(self):
        from accelerate.data_loader import BatchSamplerShard
        from meftune.training.sft.batching import ExactTailBatches

        for n, micro, world in [(50000,3,8), (208696,16,8), (21,2,4), (17,3,8), (8,5,8)]:
            batches = ExactTailBatches(range(n), micro, world)
            ranks = [list(BatchSamplerShard(batches, num_processes=world, process_index=i, even_batches=False))
                     for i in range(world)]
            self.assertEqual(len({len(r) for r in ranks}), 1)
            self.assertTrue(all(1 <= len(batch) <= micro for rank in ranks for batch in rank))
            self.assertEqual([x for group in zip(*ranks) for batch in group for x in batch], list(range(n)))
