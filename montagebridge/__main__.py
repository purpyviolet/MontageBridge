"""Run from the project root: python -m montagebridge --help."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .bwc import BWC
from .data import PEOPLE, SEED_PAIRS, TARGET, TEST_IMAGES, inputs, load_gallery, load_model, save_model
from .encoder import FusedEncoder
from .retrieval import ranks, retrieve
from .training import correction_loss, fit_bwc, fit_encoder, source_phase, update


def smoke(_):
    torch.manual_seed(7)
    model = FusedEncoder().eval().requires_grad_(False)
    phase = torch.zeros(3, 96), torch.ones(3, 96)
    bwc = BWC()
    x = model.canonicalize(torch.randn(32, 17, 175))
    clean, ctx = x.chunk(2)
    torch.testing.assert_close(bwc(clean)[0], clean, rtol=0, atol=0)
    bank = torch.nn.functional.normalize(torch.randn(4, 16, 1024), dim=-1)
    loss = correction_loss(model, phase, bwc, clean, ctx, model(clean, phase),
                           bank, torch.arange(16), torch.linspace(-.6, .6, 41))
    update(bwc, torch.optim.AdamW(bwc.parameters(), lr=1e-4), loss)
    scores, code = retrieve(model, phase, bwc.eval(), x[:16], bank[0])
    if scores.shape != (16, 16) or code.shape != (9,) or not np.any(code):
        raise RuntimeError("Unexpected synthetic output")
    for axis in (0, 1):
        np.testing.assert_allclose(np.exp(scores).sum(axis), 1/16, atol=2e-7)
    print("PASS: synthetic CPU | BWC identity + one update | 9 coefficients | 16x16 statistical STAGE")


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    people, visual, _ = inputs(args.data, args.source, training=True, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = fit_encoder(people, visual, args.device, seed=args.seed)
    phase = source_phase(encoder, people, len(visual), args.device)
    bwc, proto = fit_bwc(encoder, phase, people, visual, args.device, seed=SEED_PAIRS[args.seed])
    save_model(args.output, args.source, encoder, phase, bwc, proto, seed=args.seed)
    print("Saved final source model:", args.output)


def predict(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    src, encoder, phase, bwc, proto = load_model(args.model, deployment=True)
    target = TARGET[src]
    people, visual, ids = inputs(args.data, target, training=False, seed=encoder.source_seed,
                                 preprojected=args.gallery is not None)
    gallery = (load_gallery(args.gallery, args.model, src, ids) if args.gallery is not None
               else proto.project(visual, fused_only=True))
    scores, codes = [], []
    for i, person in enumerate(people, 1):
        eeg = person(torch.arange(TEST_IMAGES), "cpu")
        s, z = retrieve(encoder, phase, bwc if args.front == "bwc" else None, eeg, gallery)
        scores.append(s)
        codes.append(z)
        print(f"{target}: {i}/{len(people)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f, target=target, gallery_ids=ids, scores=scores, codes=codes, front=args.front,
                 source_seed=encoder.source_seed)


def read_batch(predictions, label_path):
    with np.load(predictions, allow_pickle=False) as bundle:
        target, scores, ids = str(bundle["target"]), bundle["scores"], bundle["gallery_ids"]
        front = str(bundle["front"])
        seed = int(bundle.get("source_seed", 2025))
    if target not in PEOPLE or seed not in SEED_PAIRS:
        raise ValueError("Unknown target or source seed")
    expected = (PEOPLE[target], TEST_IMAGES, TEST_IMAGES)
    if scores.shape != expected or ids.shape != (TEST_IMAGES,) or len(set(ids)) != TEST_IMAGES:
        raise ValueError("Incomplete predictions")
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    if labels["target"] != target or labels["gallery_ids"] != ids.tolist():
        raise ValueError("Target or gallery mismatch")
    truth = np.asarray(labels["indices"])
    if truth.shape != expected[:2]:
        raise ValueError("Expected one label per query and participant")
    rows = np.stack([ranks(s, y) for s, y in zip(scores, truth)])
    counts = np.stack([np.bincount(y.astype(np.int64), minlength=TEST_IMAGES) for y in truth])
    return (target, front, seed, tuple(ids)), rows, counts


def report(key, rows, **settings):
    target, front, seed, _ = key
    per_person = np.stack([(rows <= k).mean(1) * 100 for k in (1, 5)], 1)
    print(json.dumps(dict(target=target, front=front, source_seed=seed,
                          metrics=["top1_pct", "top5_pct"], **settings,
                          mean=per_person.mean(0).tolist(), participants=per_person.tolist())))


def score(args):
    key, rows, counts = read_batch(args.predictions, args.labels)
    if not np.all(counts == 1):
        raise ValueError("Official pooled evaluation requires each image once per person")
    report(key, rows, protocol="pooled")


def score_repeats(args):
    # Rows are matched in separate 200-way problems, never as one larger gallery.
    expected = 12 if args.design == "cross-session" else 6
    for paths in (args.predictions, args.labels):
        if len(paths) != expected or len({p.resolve() for p in paths}) != expected:
            raise ValueError(f"Expected {expected} distinct files in complementary pairs")
    batches = []
    for i, (predictions, labels) in enumerate(zip(args.predictions, args.labels)):
        key, rows, counts = read_batch(predictions, labels)
        if not i:
            first = key
        if key != first:
            raise ValueError("Cannot mix targets, methods, seeds or gallery orders")
        if np.any(counts > 2) or np.any(np.count_nonzero(counts, axis=1) != args.coverage):
            raise ValueError("Wrong image coverage or multiplicity")
        if i % 2 == 0:
            previous = counts
        elif not np.all(previous + counts == 2):
            raise ValueError("Each complementary pair must cover each image twice")
        batches.append(rows)
    report(first, np.concatenate(batches, axis=1), protocol=args.design,
           coverage=args.coverage, batches_per_participant=expected)


def main():
    parser = argparse.ArgumentParser(description="MontageBridge EEG retrieval")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("smoke", help="Run a synthetic CPU check").set_defaults(run=smoke)
    fit = commands.add_parser("train", help="Train from prepared source EEG and visual features")
    fit.add_argument("--source", choices=tuple(PEOPLE), required=True)
    fit.add_argument("--seed", type=int, choices=tuple(SEED_PAIRS), default=2025,
                     help="Source retriever seed; automatically selects its paired BWC seed")
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.set_defaults(run=train)
    test = commands.add_parser("predict", help="Retrieve on the opposite unlabeled cohort")
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--gallery", type=Path, help="Matched source-projected gallery NPZ instead of visual.npy")
    test.add_argument("--front", choices=("bwc", "none"), default="bwc")
    test.set_defaults(run=predict)
    for command in (fit, test):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("score", help="Compute official pooled metrics after inference")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.set_defaults(run=score)
    repeats = commands.add_parser("score-repeats", help="Score complementary batches for Table S18")
    repeats.add_argument("--design", choices=("pooled-copies", "cross-session"), required=True)
    repeats.add_argument("--coverage", type=int, choices=(100, 150, 200), required=True)
    repeats.add_argument("--predictions", type=Path, nargs="+", required=True)
    repeats.add_argument("--labels", type=Path, nargs="+", required=True)
    repeats.set_defaults(run=score_repeats)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        args.run(args)


if __name__ == "__main__":
    main()
