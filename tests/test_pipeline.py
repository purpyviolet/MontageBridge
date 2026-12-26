"""Synthetic CPU tests. No datasets, model downloads or network calls."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from montagebridge.__main__ import score
from montagebridge.bwc import AXES, BWC, coordinates, descriptors, normalize
from montagebridge.data import Participant, channels, inputs, load_model, save_model
from montagebridge.encoder import FusedEncoder
from montagebridge.retrieval import ranks
from montagebridge.stage import _restart, stage
from montagebridge.training import encoder_loss, episode, source_phase, source_statistics


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=2)
        cls.addClassCleanup(cls.limits.restore_original_limits)
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(12)

    def test_response(self):
        b = BWC()
        self.assertEqual(sum(p.numel() for p in b.parameters()), 52489)
        x = normalize(torch.randn(8, 17, 175))
        self.assertEqual(descriptors(x).shape, (8, 271))
        self.assertTrue(torch.equal(x, b(x)[0]))
        self.assertTrue(torch.equal(x, b.operator.simulate(x, torch.zeros(41))))
        for sign in (-1, 1):
            z = torch.zeros(9)
            z[0] = sign
            torch.testing.assert_close(coordinates(z), torch.arange(175.) + sign * 10)
        with torch.no_grad():
            b.estimator[-1].weight.uniform_(-.1, .1)
        y, code = b(x)
        self.assertEqual(code.shape, (9,))
        self.assertTrue((code.abs() <= 1).all())
        yy, zz = b(x.flip(0))
        torch.testing.assert_close(code, zz)
        torch.testing.assert_close(y, yy.flip(0), atol=2e-4, rtol=1e-4)
        (y * torch.randn_like(y)).mean().backward()
        self.assertEqual(b.estimator[-1].bias.grad.count_nonzero().item(), 9)

    def test_train_partition(self):
        order = torch.randperm(16540)
        all_queries = []
        for start in range(0, len(order), 200):
            q, ctx = episode(order, start)
            self.assertEqual(ctx.unique().numel(), 200)
            self.assertFalse(torch.isin(q, ctx).any())
            all_queries.append(q)
        self.assertEqual(len(all_queries[-1]), 140)
        self.assertTrue(torch.equal(order, torch.cat(all_queries)))

    def test_source_and_reload(self):
        x = torch.randn(12, 17, 175)
        v = torch.nn.functional.normalize(torch.randn(12, 1024))
        model = FusedEncoder()
        loss = encoder_loss(model, x, x.flip(0), v, torch.arange(12), torch.Generator())
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        model.eval().requires_grad_(False)
        people = [lambda i, dev: x[i].to(dev), lambda i, dev: x.flip(0)[i].to(dev)]
        phase = source_phase(model, people, 12, "cpu")
        proto, mean, scale = source_statistics(model, phase, people, v.numpy(), "cpu")
        b = BWC().eval()
        b.mean.copy_(torch.from_numpy(mean))
        b.scale.copy_(torch.from_numpy(scale))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.npz"
            save_model(file, "alljoined", model, phase, b, proto)
            src, restored, ref, head, maps = load_model(file)
            self.assertEqual(src, "alljoined")
            self.assertFalse(head.training or restored.training)
            for k, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[k]))
            torch.testing.assert_close(model(x, phase), restored(x, ref), rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(proto.project(v.numpy()), maps.project(v.numpy()))
            for k, value in b.state_dict().items():
                self.assertTrue(torch.equal(value, head.state_dict()[k]))

    def test_channel_and_split_guards(self):
        with self.assertRaises(ValueError):
            channels(AXES[:-1] + [AXES[0]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s01.npy"
            x = np.arange(17*175, dtype=np.float32).reshape(1, 17, 175)
            np.save(path, x[:, ::-1])
            meta = dict(channels=AXES[::-1], start_ms=0, sample_rate=250, image_ids=["A"])
            path.with_suffix(".json").write_text(json.dumps(meta))
            person = Participant(path, 1, ["A"])
            np.testing.assert_array_equal(person(torch.arange(1), "cpu").numpy(), x)
            del person
            with self.assertRaises(ValueError):
                Participant(path, 1, ["B"])
            (path.parent / "manifest.json").write_text(json.dumps(
                dict(dataset="eeg2", split="test", visual_source="alljoined")))
            with self.assertRaises(ValueError):
                inputs(path.parent, "eeg2", training=True)

    def test_statistics_reset_and_transport(self):
        # Distinct hypercube vertices with a known permutation of the gallery.
        g = torch.cartesian_prod(*[torch.tensor([-1., 1.])] * 4)
        q = g.roll(3, 0)
        a = stage(q, g)
        np.testing.assert_array_equal(a.argmax(1), np.roll(np.arange(16), 3))
        for axis in (0, 1):
            np.testing.assert_allclose(np.exp(a).sum(axis), 1/16, atol=2e-7)
        permutation = torch.randperm(len(q))
        b = stage(q[permutation], g)
        np.testing.assert_allclose(b, a[permutation], atol=1e-8, rtol=1e-9)
        np.testing.assert_allclose(stage(q, g), a, atol=1e-10)

    def test_dual_restart(self):
        logits = np.random.default_rng(17).normal(size=(16, 16)) * 15
        p = _restart(logits)
        for axis in (0, 1):
            np.testing.assert_allclose(p.sum(axis), 1/16, atol=1e-8, rtol=0)

    def test_score_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(labels=Path(tmp)/"labels.json", predictions=Path(tmp)/"out.npz")
            ids = [str(i) for i in range(200)]
            indices = [np.roll(np.arange(200), 7).tolist() for _ in range(10)]
            scores = np.eye(200)[indices]
            np.savez(args.predictions, scores=scores, target="eeg2", front="bwc", gallery_ids=ids)
            labels = dict(target="eeg2", gallery_ids=ids, indices=indices)
            args.labels.write_text(json.dumps(labels))
            with redirect_stdout(StringIO()) as capture:
                score(args)
            self.assertEqual(json.loads(capture.getvalue())["mean"], [100, 100])
            labels["gallery_ids"].reverse()
            args.labels.write_text(json.dumps(labels))
            with self.assertRaises(ValueError):
                score(args)

    def test_ranks(self):
        np.testing.assert_array_equal(ranks(np.ones((3, 3)), [2, 0, 1]), [3, 1, 2])
        with self.assertRaises(ValueError):
            ranks(np.eye(2), [1, -1])


if __name__ == "__main__":
    unittest.main()
