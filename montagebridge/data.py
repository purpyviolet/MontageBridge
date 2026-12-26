"""Prepared input and portable array-only checkpoint contracts."""
import json

import numpy as np
import torch

from .bwc import AXES, BWC
from .encoder import FusedEncoder
from .retrieval import Prototypes


PEOPLE = {"eeg2": 10, "alljoined": 20}
TARGET = {"eeg2": "alljoined", "alljoined": "eeg2"}
TRAIN_IMAGES = 16540
TEST_IMAGES = 200


def channels(names):
    if len(names) != 17 or set(names) != set(AXES):
        raise ValueError("Expected 17 unique posterior axes. Missing: " + str(set(AXES) - set(names)))
    return [names.index(a) for a in AXES]


def array(path, shape):
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != shape or values.dtype != np.float32:
        raise ValueError(f"Expected float32 {shape} at {path}")
    return values


class Participant:
    def __init__(self, path, n, image_ids=None):
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.order = channels(metadata["channels"])
        if metadata["sample_rate"] != 250 or metadata["start_ms"] != 0:
            raise ValueError("Expected 250 Hz and onset at sample 0")
        if image_ids is not None and metadata["image_ids"] != image_ids:
            raise ValueError("Source image order mismatch")
        self.data = array(path, (n, 17, 175))

    def __call__(self, indices, device):
        selected = self.data[indices.numpy()][:, self.order]
        return torch.from_numpy(np.ascontiguousarray(selected)).to(device)


def inputs(root, dataset, training):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    split, n = ("train", TRAIN_IMAGES) if training else ("test", TEST_IMAGES)
    if (meta["dataset"], meta["split"], meta["visual_source"]) != (
            dataset, split, dataset if training else TARGET[dataset]):
        raise ValueError("Unexpected EEG split, dataset or visual source")
    ids = meta["image_ids"]
    if len(ids) != n or len(set(ids)) != n or not all(isinstance(s, str) and s for s in ids):
        raise ValueError(f"Expected {n} unique image names")
    people = [Participant(root / f"s{i:02d}.npy", n, ids if training else None)
              for i in range(1, PEOPLE[dataset]+1)]
    visual = np.array(array(root / "visual.npy", (n, 1024)))
    if not np.allclose(np.linalg.norm(visual, axis=1), 1., atol=1e-4):
        raise ValueError("Expected unit-normalized source-adapted image features")
    return people, visual, ids


def save_model(path, source, encoder, phase, bwc, proto):
    tensors = {f"{name}.{k}": v.detach().cpu().numpy()
               for name, model in (("encoder", encoder), ("bwc", bwc))
               for k, v in model.state_dict().items()}
    with path.open("xb") as f:
        np.savez(f, source=source, axes=AXES, phase=torch.stack(phase).cpu().numpy(),
                 mean_v=proto.mean_v, mean_q=proto.mean_q, maps=proto.maps, **tensors)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        source = str(data["source"])
        if source not in PEOPLE or data["axes"].tolist() != AXES:
            raise ValueError("Wrong source or channel order")
        encoder, bwc = FusedEncoder(), BWC()
        for prefix, model in (("encoder.", encoder), ("bwc.", bwc)):
            state = {k[len(prefix):]: torch.from_numpy(data[k]) for k in data if k.startswith(prefix)}
            if not all(torch.isfinite(v).all() for v in state.values()):
                raise ValueError("Nonfinite model tensor")
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
        phase = torch.from_numpy(data["phase"])
        if (phase.shape != (2, 3, 96) or not torch.isfinite(phase).all()
                or (phase[1] <= 0).any() or (bwc.scale <= 0).any()):
            raise ValueError("Invalid source statistics")
        proto = Prototypes(data["mean_v"], data["mean_q"], data["maps"])
        for a, shape in ((proto.mean_v, (1024,)), (proto.mean_q, (4, 1024)),
                         (proto.maps, (4, 1024, 1024))):
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid source prototypes")
        return source, encoder, tuple(phase), bwc, proto
