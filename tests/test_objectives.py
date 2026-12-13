import os
import tempfile
import unittest
from importlib.util import find_spec
from types import SimpleNamespace as NS


def reference(x, y, kind):
    import torch

    if kind in ("centered_logit_l2", "centered_cosine"):
        x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    if kind == "centered_cosine":
        x = torch.nn.functional.normalize(x, eps=1e-6)
        y = torch.nn.functional.normalize(y, eps=1e-6)
        return (x - y).square().sum(-1) * 0.5
    if kind == "jsd":
        p, q = x.softmax(-1), y.softmax(-1)
        m = (p + q) / 2
        return (p * (p.log() - m.log()) + q * (q.log() - m.log())).sum(-1) / 2
    return (x - y).square().mean(-1)


KINDS = ("raw_logit_l2", "centered_logit_l2", "centered_cosine", "jsd")


def shards_worker(rank, path):
    import torch
    import torch.distributed as dist

    from meftune.objectives.tying import global_mean, tie_rows

    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        g = torch.Generator().manual_seed(12)
        a, b = [torch.randn(5, 7, dtype=torch.float64, generator=g) for _ in range(2)]
        sl = slice(0, 3) if rank == 0 else slice(3, None)
        for kind in KINDS:
            x, y = a.clone().requires_grad_(), b.clone().requires_grad_()
            s, t = a[:, sl].clone().requires_grad_(), b[:, sl].clone().requires_grad_()
            dense = reference(x, y, kind)
            partial = tie_rows(s, t, kind, group=dist.group.WORLD)
            torch.testing.assert_close(partial, dense)
            dense.sum().backward()
            partial.sum().backward()
            torch.testing.assert_close(s.grad, x.grad[:, sl])
            torch.testing.assert_close(t.grad, y.grad[:, sl])
        # Three CE targets on one rank and one on the other. All tie positions on rank one.
        p = torch.tensor(2.0, requires_grad=True)
        n_ce, n_tie = [(3, 0), (1, 2)][rank]
        counts = torch.tensor([n_ce, n_tie])
        dist.all_reduce(counts)
        loss = global_mean(
            p * n_ce, int(counts[0]), data_parallel_size=2
        ) + global_mean(p.square() * n_tie, int(counts[1]), data_parallel_size=2)
        loss.backward()
        dist.all_reduce(p.grad)
        torch.testing.assert_close(p.grad / 2, torch.tensor(5.0))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(find_spec("torch"), "install meftune[sft]")
class ObjectiveTests(unittest.TestCase):
    def test_gloo_unequal_vocabulary_shards_and_global_denominators(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(shards_worker, args=(os.path.join(tmp, "init"),), nprocs=2)

    def test_geometry_and_degenerate_logits(self):
        import torch

        from meftune.objectives.tying import tie_rows

        x = torch.tensor(
            [[1.0, 2.0, -1.0], [1.0, 1.0, 1.0]], dtype=torch.float64, requires_grad=True
        )
        for k in KINDS:
            torch.testing.assert_close(tie_rows(x, x, k), torch.zeros_like(x[:, 0]))
            v = tie_rows(x, x * 2 + 10, k)
            self.assertTrue(torch.isfinite(torch.autograd.grad(v.sum(), x)[0]).all())
            if k != "raw_logit_l2":
                torch.testing.assert_close(tie_rows(x, x + 10, k), torch.zeros_like(v))
        torch.testing.assert_close(
            tie_rows(x, -x, "centered_cosine"), torch.tensor([2.0, 0.0], dtype=x.dtype)
        )

    def test_document_masks_rng_and_energy(self):
        import torch

        from meftune.objectives.masks import selectors
        from meftune.objectives.noise import Document, perturb

        ids = torch.tensor([[0, 3, 4, 1, 0, 3, 1, 1]])
        docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, -1]])
        assistant = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 0]], dtype=torch.bool)
        controls = ids < 2
        obj = NS(
            supervision=NS(tokens="all"),
            noise=NS(
                tokens="all",
                exclude_template_controls=False,
                scheme="neftune",
                alpha=3.0,
            ),
            tying=NS(tokens="all"),
        )
        masks = selectors(ids, ids, docs, assistant, controls, obj, [0, 1])
        self.assertEqual(masks.targets.tolist(), [[3, 4, 1, -100, 3, 1, -100, -100]])
        self.assertEqual(masks.noise.nonzero()[:, 1].tolist(), [1, 2, 5])
        self.assertEqual(masks.tie.sum().item(), 7)
        obj.supervision.tokens = "assistant"
        second = selectors(ids, ids, docs, assistant, controls, obj, [0, 1])
        torch.testing.assert_close(masks.noise, second.noise)
        torch.testing.assert_close(masks.tie, second.tie)
        obj.tying.tokens = "supervised_predictions"
        self.assertEqual(
            selectors(ids, ids, docs, assistant, controls, obj, [0, 1])
            .tie.sum()
            .item(),
            4,
        )
        x = torch.zeros(1, 8, 256)
        segments = [Document(0, 0, 4, "a", 0), Document(0, 4, 3, "b", 0)]
        a = perturb(x, masks.noise, segments, obj.noise, seed=2, view=0)
        b = perturb(x, masks.noise, segments, obj.noise, seed=2, view=1)
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(a[~masks.noise], x[~masks.noise]))
        torch.testing.assert_close(
            a[:, 4:7],
            perturb(
                x[:, 4:7],
                masks.noise[:, 4:7],
                [Document(0, 0, 3, "b", 0)],
                obj.noise,
                seed=2,
                view=0,
            ),
        )
        obj.noise.scheme = "fixed_reference"
        obj.noise.reference_length = 1
        fixed = perturb(x, masks.noise, segments, obj.noise, seed=2, view=0)
        torch.testing.assert_close(fixed[:, :4], 2 * a[:, :4])
