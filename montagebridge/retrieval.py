"""Source prototype regression, unlabeled inference and separate scoring."""
from dataclasses import dataclass

import numpy as np
import torch

from .stage import stage


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or (norm < 1e-12).any():
        raise ValueError("Invalid visual feature")
    return x / norm


@dataclass
class Prototypes:
    mean_v: np.ndarray
    mean_q: np.ndarray
    maps: np.ndarray

    @classmethod
    def fit(cls, visual, mean_views):
        v = unit(visual)
        if v.ndim != 2 or mean_views.shape != (len(v), 4, 1024):
            raise ValueError("Expected matching source images and four EEG views")
        x = v - v.mean(0)
        gram = x.T @ x / len(x)
        ridge = max(.01 * np.trace(gram) / len(gram), 1e-12)
        center = mean_views.mean(0)
        cross = (x.T @ (mean_views - center).reshape(len(x), -1)) / len(x)
        maps = np.linalg.solve(gram + ridge * np.eye(len(gram)), cross)
        return cls(v.mean(0), center, maps.reshape(len(gram), 4, 1024).transpose(1, 0, 2))

    def project(self, visual, fused_only=False):
        x = unit(visual) - self.mean_v
        if fused_only:
            return x @ self.maps[0] + self.mean_q[0]
        return np.stack([x @ w + b for w, b in zip(self.maps, self.mean_q)], axis=1)


@torch.no_grad()
def retrieve(encoder, phase, bwc, eeg, gallery):
    """One participant per call. Gallery contains projected fused prototypes."""
    if encoder.training or (bwc is not None and bwc.training):
        raise ValueError("Call eval() before retrieval")
    if gallery.shape != (len(eeg), 1024):
        raise ValueError("Expected one 1024-D gallery row per query")
    x = encoder.canonicalize(eeg)
    corrected, code = bwc(x) if bwc is not None else (x, x.new_zeros(9))
    q = encoder(corrected, phase, fused_only=True)
    return stage(q.cpu(), gallery), code.cpu().numpy()


def ranks(scores, truth):
    scores, truth = np.asarray(scores), np.asarray(truth)
    if scores.ndim != 2 or not np.isfinite(scores).all() or truth.shape != (len(scores),):
        raise ValueError("Expected finite scores and one label per query")
    if truth.dtype.kind not in "iu" or (truth < 0).any() or (truth >= scores.shape[1]).any():
        raise ValueError("Expected zero-based integer gallery indices")
    order = np.argsort(-scores, axis=1, kind="stable")
    return (order == truth[:, None]).argmax(1) + 1
