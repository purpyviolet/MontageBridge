"""Run from the project root: python -m montagebridge --help."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .bwc import BWC
from .data import PEOPLE, TARGET, TEST_IMAGES, inputs, load_model, save_model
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
    people, visual, _ = inputs(args.data, args.source, training=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = fit_encoder(people, visual, args.device)
    phase = source_phase(encoder, people, len(visual), args.device)
    bwc, proto = fit_bwc(encoder, phase, people, visual, args.device)
    save_model(args.output, args.source, encoder, phase, bwc, proto)
    print("Saved final source model:", args.output)


def predict(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    src, encoder, phase, bwc, proto = load_model(args.model)
    target = TARGET[src]
    people, visual, ids = inputs(args.data, target, training=False)
    gallery = proto.project(visual, fused_only=True)
    scores, codes = [], []
    for i, person in enumerate(people, 1):
        eeg = person(torch.arange(TEST_IMAGES), "cpu")
        s, z = retrieve(encoder, phase, bwc if args.front == "bwc" else None, eeg, gallery)
        scores.append(s)
        codes.append(z)
        print(f"{target}: {i}/{len(people)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f, target=target, gallery_ids=ids, scores=scores, codes=codes, front=args.front)


def score(args):
    with np.load(args.predictions, allow_pickle=False) as bundle:
        target, scores, ids = str(bundle["target"]), bundle["scores"], bundle["gallery_ids"]
        front = str(bundle["front"])
    expected = (PEOPLE[target], TEST_IMAGES, TEST_IMAGES)
    if scores.shape != expected or len(set(ids)) != TEST_IMAGES:
        raise ValueError("Incomplete predictions")
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    if labels["target"] != target or labels["gallery_ids"] != ids.tolist():
        raise ValueError("Target or gallery mismatch")
    truth = np.asarray(labels["indices"])
    if truth.shape != expected[:2] or not np.all(np.sort(truth) == np.arange(TEST_IMAGES)):
        raise ValueError("Official pooled evaluation requires each image once per person")
    rows = np.stack([ranks(s, y) for s, y in zip(scores, truth)])
    per_person = np.stack([(rows <= k).mean(1) * 100 for k in (1, 5)], 1)
    print(json.dumps(dict(target=target, front=front, metrics=["top1_pct", "top5_pct"],
                          mean=per_person.mean(0).tolist(), participants=per_person.tolist())))


def main():
    parser = argparse.ArgumentParser(description="MontageBridge EEG retrieval")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("smoke", help="Run a synthetic CPU check").set_defaults(run=smoke)
    fit = commands.add_parser("train", help="Train from prepared source EEG and visual features")
    fit.add_argument("--source", choices=tuple(PEOPLE), required=True)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.set_defaults(run=train)
    test = commands.add_parser("predict", help="Retrieve on the opposite unlabeled cohort")
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--front", choices=("bwc", "none"), default="bwc")
    test.set_defaults(run=predict)
    for command in (fit, test):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("score", help="Compute official pooled metrics after inference")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.set_defaults(run=score)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        args.run(args)


if __name__ == "__main__":
    main()
