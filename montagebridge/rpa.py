"""Build visual.npy from local H/14 weights, THINGS images and source EEG."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import PEOPLE, SEED_PAIRS, TARGET, TRAIN_IMAGES, Participant, array
from .prepare import ORDER, check_ids, image_paths
from .training import update


class PatchProjection(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout, kernel in [(1280, 256, 1), (256, 256, 3), (256, 1280, 1)]:
            layers.extend([nn.Conv2d(cin, cout, kernel, padding=kernel//2),
                           nn.GroupNorm(32, cout), nn.GELU()])
        self.residual = nn.Sequential(*layers)
        self.linear = nn.Linear(1280, 1024)

    def forward(self, x):
        return self.linear((x + self.residual(x)).mean((2, 3)))


class SourceAdapter(nn.Module):
    """Source EEG projection and RPA visual teacher, trained jointly."""
    def __init__(self):
        super().__init__()
        self.eeg = nn.Linear(17 * 175, 1024)
        self.skip = nn.Sequential(nn.GELU(), nn.Linear(1024, 1024), nn.Dropout(.5))
        self.norm = nn.LayerNorm(1024)
        self.visual = PatchProjection()
        self.scale = nn.Parameter(torch.tensor(math.log(1 / .07)))

    def forward(self, eeg, patches):
        x = self.eeg(eeg.flatten(1))
        brain = F.normalize(self.norm(x + self.skip(x)), dim=1)
        # Recompute patch activations, but use all negatives in a single batch.
        chunks = [checkpoint(self.visual, part.to(eeg.device), use_reentrant=False)
                  for part in patches.split(32)]
        images = F.normalize(torch.cat(chunks), dim=1)
        logits = self.scale.exp() * brain @ images.T
        truth = torch.arange(len(x), device=x.device)
        return (F.cross_entropy(logits, truth) + F.cross_entropy(logits.T, truth)) / 2


def vision_model(path):
    from safetensors import safe_open
    from transformers import CLIPVisionConfig, CLIPVisionModel

    config = CLIPVisionConfig(hidden_size=1280, intermediate_size=5120, num_hidden_layers=11,
                              num_attention_heads=16, patch_size=14, image_size=224, hidden_act="gelu")
    config._attn_implementation = "eager"
    vision = CLIPVisionModel(config)
    with safe_open(path, framework="pt", device="cpu") as weights:
        vision.load_state_dict({key: weights.get_tensor(key) for key in vision.state_dict()})
    return vision.eval().requires_grad_(False)


def patch_grid(hidden):
    if hidden.shape[1:] != (257, 1280):
        raise ValueError("Expected CLS plus 256 H/14 patch tokens")
    return hidden[:, 1:].transpose(1, 2).reshape(-1, 1280, 16, 16)


@torch.no_grad()
def extract(args):
    from PIL import Image
    from torchvision import transforms as T

    paths = image_paths(args.images, args.split)
    transform = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
        T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
    ])
    model = vision_model(args.weights).to(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    bank = np.lib.format.open_memmap(args.output / "patches.npy", mode="w+", dtype=np.float32,
                                     shape=(len(paths), 1280, 16, 16))
    for start in range(0, len(paths), 32):
        pixels = []
        for path in paths[start:start+32]:
            with Image.open(path) as image:
                pixels.append(transform(image.convert("RGB")))
        hidden = model(torch.stack(pixels).to(args.device)).last_hidden_state
        if not torch.isfinite(hidden).all():
            raise ValueError(f"Nonfinite patch features at image {start}")
        bank[start:start+len(pixels)] = patch_grid(hidden).cpu().numpy()
    bank.flush()
    (args.output / "ids.json").write_text(json.dumps([p.name for p in paths]), encoding="utf-8")


def load_inputs(args, split):
    meta = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    ids = json.loads((args.patches / "ids.json").read_text(encoding="utf-8"))
    check_ids(ids, split)
    expected = args.source if split == "train" else TARGET[args.source]
    if (meta["dataset"], meta["split"], meta["visual_source"], meta.get("visual_seed", 2025),
            meta["image_ids"]) != (expected, split, args.source, args.seed, ids):
        raise ValueError("Dataset, split, source, seed or image order mismatch")
    return array(args.patches / "patches.npy", (len(ids), 1280, 16, 16)), ids


@torch.no_grad()
def project(model, patches, device, output):
    model.eval()
    rows = []
    for start in range(0, len(patches), 32):
        part = torch.tensor(patches[start:start+32], device=device)
        rows.append(F.normalize(model(part), dim=-1).cpu().numpy())
    features = np.concatenate(rows)
    if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid visual embeddings")
    with output.open("xb") as stream:
        np.save(stream, features)


def fit(args):
    if args.adapter.exists() or (args.data / "visual.npy").exists():
        raise FileExistsError("Choose a new adapter path and TRAIN directory")
    patches, ids = load_inputs(args, "train")
    people = [Participant(args.data / f"s{i:02d}.npy", TRAIN_IMAGES, ids)
              for i in range(1, PEOPLE[args.source]+1)]
    torch.manual_seed(args.seed)
    model = SourceAdapter().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(.9, .995), weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
    rng = torch.Generator().manual_seed(args.seed + 911)
    for epoch in range(25):
        for index in torch.randperm(len(people), generator=rng).tolist():
            for batch in torch.randperm(TRAIN_IMAGES, generator=rng).split(512):
                eeg = people[index](batch, args.device)
                loss = model(eeg, torch.from_numpy(patches[batch.numpy()]))
                update(model, opt, loss)
        schedule.step()
        print(f"RPA epoch {epoch+1}/25", flush=True)
    args.adapter.parent.mkdir(parents=True, exist_ok=True)
    with args.adapter.open("xb") as stream:
        np.savez(stream, source=args.source, seed=args.seed,
                 **{k: v.cpu().numpy() for k, v in model.visual.state_dict().items()})
    project(model.visual, patches, args.device, args.data / "visual.npy")


def export(args):
    patches, _ = load_inputs(args, "test")
    visual = PatchProjection()
    with np.load(args.adapter, allow_pickle=False) as saved:
        if str(saved["source"]) != args.source or int(saved["seed"]) != args.seed:
            raise ValueError("Wrong source or seed for gallery")
        visual.load_state_dict({k: torch.from_numpy(saved[k]) for k in visual.state_dict()})
    project(visual.to(args.device), patches, args.device, args.data / "visual.npy")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for func in (extract, fit, export):
        cmd = commands.add_parser(func.__name__)
        cmd.set_defaults(run=func)
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if func is extract:
            cmd.add_argument("--split", choices=ORDER, required=True)
            for key in ("images", "weights", "output"):
                cmd.add_argument("--" + key, type=Path, required=True)
        else:
            cmd.add_argument("--source", choices=PEOPLE, required=True)
            cmd.add_argument("--seed", type=int, choices=SEED_PAIRS, default=2025)
            for key in ("data", "patches", "adapter"):
                cmd.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
