"""Small CPU fixtures for preprocessing and the RPA teacher."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from montagebridge.bwc import AXES
from montagebridge.prepare import alljoined_epochs, ubp_means, visual_events
from montagebridge.rpa import SourceAdapter, patch_grid, project


class Preparation(unittest.TestCase):
    def test_ubp(self):
        names = AXES[::-1] + [f"unused_{i}" for i in range(46)]
        x = np.random.default_rng(10).normal(size=(2, 4, 63, 250)).astype(np.float16)
        data = dict(ch_names=names, times=np.arange(-50, 250) / 250, eeg=x,
                    img=np.array([["a.jpg"] * 4, ["b.jpg"] * 4]))
        y = ubp_means(data, ["a.jpg", "b.jpg"], 4)
        np.testing.assert_allclose(y, x.astype(np.float32).mean(1)[:, 16::-1, :175], atol=1e-6)
        with self.assertRaises(ValueError):
            ubp_means(data, ["b.jpg", "a.jpg"], 4)

    def test_alljoined(self):
        sample = np.array([50, 51, 51, 100, 743, 744])
        annotations = SimpleNamespace(onset=sample / 256, description=[
            "stim_test,10", "stim_test,11", "stim_test,10", "oddball,1", "stim_test,10", "stim_test,11"])
        raw = SimpleNamespace(annotations=annotations, first_time=0, n_times=1000,
                              time_as_index=lambda t, use_rounding: np.rint(256*t).astype(int))
        np.testing.assert_array_equal(visual_events(raw, "stim_test", {10: 0, 11: 1}), [[51, 1], [743, 0]])
        uv = np.zeros((2, 17, 308))
        uv[0, 0, 51] = 1
        uv[1, 1, 179] = 1
        y = alljoined_epochs(uv)
        self.assertEqual(y.shape, (2, 17, 175))
        self.assertEqual((y[0, 0].argmax(), y[1, 1].argmax()), (0, 125))
        np.testing.assert_allclose(y.mean(1), 0, atol=1e-15)

    def test_teacher(self):
        torch.manual_seed(2025)
        model = SourceAdapter()
        tokens = torch.randn(3, 257, 1280)
        grid = patch_grid(tokens)
        torch.testing.assert_close(grid[:, :, 1, 2], tokens[:, 19])
        loss = model(torch.randn(3, 17, 175), grid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "visual.npy"
            project(model.visual, grid.numpy(), "cpu", path)
            a = np.load(path, allow_pickle=False)
            self.assertEqual(a.shape, (3, 1024))
            np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1., atol=1e-6)
            with self.assertRaises(FileExistsError):
                project(model.visual, grid.numpy(), "cpu", path)
