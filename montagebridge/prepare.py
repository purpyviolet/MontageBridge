"""Convert the official pooled EEG inputs. No model fitting or downloads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import firwin, resample_poly

from .bwc import AXES
from .data import PEOPLE, SEED_PAIRS, TARGET, TEST_IMAGES


# SHA-256 of newline-joined image basenames, without a trailing newline.
ORDER = {
    "train": "2cc137dae87978944484ed3fdbb1e5cb2a79aa8ba78cba8fbb45cf9cd50fc46a",
    "test": "baa6a08981ada35e641bab2e0d017d92e010c595e95b61de8e67a52d3686cc73",
}
FIR = firwin(2561, 1 / 128, window=("kaiser", 5.0))


def check_ids(ids, split):
    if sha256("\n".join(ids).encode()).hexdigest() != ORDER[split]:
        raise ValueError(f"Unexpected {split} image identities or row order")


def image_paths(root, split):
    folder = root / ("training_images" if split == "train" else "test_images")
    paths = sorted(folder.glob("*/*.jpg"), key=lambda p: p.as_posix())
    check_ids([p.name for p in paths], split)
    return paths


def ubp_means(record, ids, repeats):
    x = record["eeg"]
    names = list(record["ch_names"])
    if len(set(names)) != 63 or len(names) != 63 or x.shape != (len(ids), repeats, 63, 250):
        raise ValueError("Expected UBP 63-channel, 250-sample repeat data")
    pick = [names.index(c) for c in AXES]
    times = np.asarray(record["times"])[-250:]
    if times.shape != (250,) or not np.allclose(times, np.arange(250) / 250, atol=1e-6):
        raise ValueError("Unexpected UBP time axis")
    # The release may repeat the image identifier along the trial axis.
    recorded = np.asarray(record["img"]).reshape(len(ids), -1)
    for name, row in zip(ids, recorded):
        if any(str(v).replace("\\", "/").split("/")[-1] != name for v in set(row)):
            raise ValueError(f"UBP image order mismatch at {name}")
    out = np.empty((len(ids), 17, 175), np.float32)
    for start in range(0, len(ids), 256):
        batch = torch.as_tensor(x[start:start+256]).float().mean(1)
        out[start:start+len(batch)] = batch[:, pick, :175].numpy()
    return out


def alljoined_epochs(uv):
    if uv.shape[1:] != (17, 308):
        raise ValueError("Expected epochs at native offsets -51 through +256")
    # Extend to offset -128 so that onset lands exactly on resampled index 125.
    padded = np.pad(uv, ((0, 0), (0, 0), (77, 0)))
    y = resample_poly(padded, 125, 128, axis=-1, window=FIR)[:, :, 100:300]
    y -= y.mean(1, keepdims=True)
    return y[:, :, 25:] - y[:, :, :25].mean(-1, keepdims=True)


def visual_events(raw, role, code_rows):
    samples = raw.time_as_index(raw.annotations.onset - raw.first_time, use_rounding=True)
    seen, events = set(), []
    for t, description in zip(samples, raw.annotations.description):
        fields = description.split(",")
        if fields[0] not in ("stim_train", "stim_test"):
            continue
        if fields[0] != role or int(fields[1]) not in code_rows:
            raise ValueError(f"Unexpected visual event: {description}")
        if t < 51 or t + 256 >= raw.n_times or t in seen:
            continue
        seen.add(t)
        events.append((t, code_rows[int(fields[1])]))
    if not events:
        raise ValueError("No usable visual events in run")
    return np.asarray(events, dtype=np.int64)


def alljoined_means(root, subject, split, ids):
    import mne
    import pandas as pd

    role = "stim_" + split
    meta = pd.read_parquet(root / "preprocessed_eeg" / subject / "stim_order.parquet",
                           columns=["partition", "image_path", "category_name"])
    rows = meta.loc[meta.partition == role].copy()
    rows["code"] = rows.image_path.map(lambda p: int(Path(p).stem))
    unique = rows[["code", "category_name"]].drop_duplicates().sort_values("code")
    if not unique.code.is_unique or unique.category_name.tolist() != [s.rsplit("_", 1)[0] for s in ids]:
        raise ValueError(f"Alljoined stimulus map mismatch for {subject}")
    code_rows = {code: i for i, code in enumerate(unique.code)}
    sums = np.zeros((len(ids), 17, 175), np.float64)
    counts = np.zeros(len(ids), np.int64)
    for session in range(1, 5):
        for block in (range(5, 20) if split == "train" else range(1, 5)):
            run = root / "raw_eeg" / subject / f"session_{session:02d}" / f"block_{block:02d}"
            edfs = list(run.glob("*.edf"))
            if len(edfs) != 1:
                raise ValueError(f"Expected one EDF directly under {run}")
            with mne.io.read_raw_edf(edfs[0], preload=False, verbose="ERROR") as raw:
                if raw.info["sfreq"] != 256 or any(raw.ch_names.count(c) != 1 for c in AXES):
                    raise ValueError(f"Unexpected sampling rate or channels in {run}")
                events = visual_events(raw, role, code_rows)
                signal = raw.get_data(picks=AXES) * 1e6  # calibrated volts to microvolts
            for start in range(0, len(events), 128):
                centers, indices = events[start:start+128].T
                samples = centers[:, None] + np.arange(-51, 257)
                epochs = alljoined_epochs(signal[:, samples].transpose(1, 0, 2))
                np.add.at(sums, indices, epochs)
                np.add.at(counts, indices, 1)
    if np.any(counts == 0):
        raise ValueError(f"Missing {split} image conditions for {subject}")
    return (sums / counts[:, None, None]).astype(np.float32), int(counts.sum())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=PEOPLE)
    cli.add_argument("split", choices=ORDER)
    cli.add_argument("--root", required=True, type=Path)
    order = cli.add_mutually_exclusive_group(required=True)
    order.add_argument("--images", type=Path, help="UBP Image_set directory")
    order.add_argument("--gallery", type=Path, help="Released projected gallery, TEST only")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--labels", type=Path, help="Separate scoring file, required for TEST")
    cli.add_argument("--seed", type=int, choices=SEED_PAIRS, default=2025)
    cli.add_argument("--trust-ubp", action="store_true", help="Allow loading trusted UBP .pt files")
    args = cli.parse_args()
    train = args.split == "train"
    source = args.dataset if train else TARGET[args.dataset]
    if args.dataset == "eeg2" and not args.trust_ubp:
        cli.error("Only use --trust-ubp with trusted original UBP files (pickle)")
    if bool(args.labels) == train:
        cli.error("Provide --labels for TEST only")
    if args.labels and (args.labels.exists() or args.labels.resolve().is_relative_to(args.output.resolve())):
        cli.error("Choose a new labels path outside the prediction directory")
    if args.gallery:
        if train or args.seed != 2025:
            cli.error("Released galleries are for reference TEST inference only")
        with np.load(args.gallery, allow_pickle=False) as gallery:
            if str(gallery["source"]) != source or str(gallery["target"]) != args.dataset:
                cli.error("Gallery direction mismatch")
            ids = gallery["gallery_ids"].tolist()
            check_ids(ids, args.split)
    else:
        ids = [p.name for p in image_paths(args.images, args.split)]
    args.output.mkdir(parents=True, exist_ok=False)
    total = 0
    info = dict(channels=AXES, sample_rate=250, start_ms=0)
    if train:
        info["image_ids"] = ids
    for person in range(1, PEOPLE[args.dataset] + 1):
        subject = f"sub-{person:02d}"
        if args.dataset == "eeg2":
            path = args.root / subject / f"{args.split}.pt"
            values = ubp_means(torch.load(path, map_location="cpu", weights_only=False),
                               ids, 4 if train else 80)
        else:
            values, count = alljoined_means(args.root, subject, args.split, ids)
            total += count
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite signal in {subject}")
        np.save(args.output / f"s{person:02d}.npy", values)
        (args.output / f"s{person:02d}.json").write_text(json.dumps(info), encoding="utf-8")
        print(subject, values.shape, flush=True)
    if args.dataset == "alljoined" and total != (1335429 if train else 324243):
        raise ValueError(f"Unexpected Alljoined trial count {total}; check the release revision")
    if not train:
        args.labels.parent.mkdir(parents=True, exist_ok=True)
        with args.labels.open("x", encoding="utf-8") as f:
            json.dump(dict(target=args.dataset, gallery_ids=ids,
                           indices=[list(range(TEST_IMAGES)) for _ in range(PEOPLE[args.dataset])]), f)
    manifest = dict(dataset=args.dataset, split=args.split, visual_source=source,
                    visual_seed=args.seed, image_ids=ids)
    (args.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
