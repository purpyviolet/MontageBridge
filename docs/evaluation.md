# Reproducing the retrieval comparisons

## Inference with a checkpoint and a projected gallery

[Download MontageBridge-weights.zip](https://github.com/purpyviolet/MontageBridge/releases/download/weights-v1/MontageBridge-weights.zip)
from the [reference release](https://github.com/purpyviolet/MontageBridge/releases/tag/weights-v1).
From the project root, extract the archive once:

```bash
python -m zipfile -e MontageBridge-weights.zip .
```

Next, [convert the official TEST data](preparation.md#checkpoint-inference).
The archive creates `weights/` with two checkpoints, two galleries and a
`manifest.json` listing each file's size and SHA-256. Filenames refer
to the **training source**: use the `eeg2` pair for Alljoined queries
and the `alljoined` pair for THINGS-EEG2 queries.

Each direction uses a separate source fit. Keep the checkpoint and its
200 source-projected EEG prototypes together. The `--gallery` option
replaces `visual.npy`; it does not project the prototypes a second time.
The other inputs follow the [prepared test format](reproduction.md#data-boundary).
Set `image_ids` in the TEST manifest to the gallery's `gallery_ids` in order.
Only the scoring command needs the separate label file.

```bash
python -m montagebridge predict --model weights/eeg2_2025_3201.npz --gallery weights/eeg2_gallery.npz --data data/alljoined_test_from_eeg2 --front bwc --output runs/aj_bwc.npz
python -m montagebridge score --predictions runs/aj_bwc.npz --labels labels/alljoined.json
python -m montagebridge predict --model weights/alljoined_2025_3201.npz --gallery weights/alljoined_gallery.npz --data data/eeg2_test_from_alljoined --front bwc --output runs/e2_bwc.npz
python -m montagebridge score --predictions runs/e2_bwc.npz --labels labels/eeg2.json
```

Check the pooled results against the reference checkpoints (seeds 2025/3201):

| Source → target | Queries | Top-1 hits | Top-5 hits |
|---|---:|---:|---:|
| THINGS-EEG2 → Alljoined | 4,000 | 652 (16.300%) | 1,446 (36.150%) |
| Alljoined → THINGS-EEG2 | 2,000 | 482 (24.100%) | 1,049 (52.450%) |

For statistical STAGE alone, use the same checkpoint and gallery, set
`--front none`, and choose a different output file. The two arms share
per-record alignment and the fused encoder. Prediction skips loading and
executing the three auxiliary heads. The EEG path with BWC has 2,052,242
parameters. Training still uses the three auxiliary heads.

The gallery NPZ contains `source`, `target`, `model_sha256`, `gallery_ids`
and `gallery` (200 by 1,024). To inspect the exact candidate order:

```python
import numpy as np

with np.load("weights/eeg2_gallery.npz", allow_pickle=False) as f:
    print(f["gallery_ids"].tolist())
```

Prediction checks the direction, checkpoint digest and candidate order.
The order lists candidates, not the answers to EEG queries.

## Training seeds (Table S4)

`train --seed` selects one row. The default is the first row. The
spatial basis always uses 3201, independently of the BWC initialization.

| RPA and encoder | Order | Partner | Augmentation | BWC | Distortion |
|---:|---:|---:|---:|---:|---:|
| 2025 | 2936 | 4736 | 3836 | 3201 | 3278 |
| 2026 | 2937 | 4737 | 3837 | 3301 | 3378 |
| 2027 | 2938 | 4738 | 3838 | 3401 | 3478 |

Use the [matching source RPA fit](preparation.md#training-from-scratch) for each row. Specify the
integer `visual_seed` in both manifests; omitted values default to 2025.
The CLI checks the declared seed, not the history of manually supplied features.
For example, after preparing both visual banks from the 2026 source fit:

```bash
python -m montagebridge train --source eeg2 --seed 2026 --data data/eeg2_train_2026 --output runs/eeg2_2026.npz --device cuda
python -m montagebridge predict --model runs/eeg2_2026.npz --data data/alljoined_test_from_eeg2_2026 --front bwc --output runs/aj_2026_bwc.npz
python -m montagebridge predict --model runs/eeg2_2026.npz --data data/alljoined_test_from_eeg2_2026 --front none --output runs/aj_2026_none.npz
```

Score each file with the matching labels. Subtract the `none` participant
mean from the `bwc` mean within each seed, then compute the mean and sample
standard deviation (`ddof=1`) of those three differences per direction.

## Repeated queries (Table S18)

Each batch has 200 queries and 200 candidates. Coverage counts **distinct
images among the queries**, not candidates retained for ranking.

| Coverage | Seen once | Seen twice | Absent |
|---:|---:|---:|---:|
| 200 | 200 | 0 | 0 |
| 150 | 100 | 50 | 50 |
| 100 | 0 | 100 | 100 |

Run `predict` independently on each prepared batch. Save one prediction
file and one corresponding label file per batch, each covering the whole
cohort. Use `score-repeats` for one direction, one method and one coverage
at a time. Supply files in matching order with complementary batches
adjacent. Every image must occur twice across each pair.

- `pooled-copies`: six batches, one complementary pair for each of three
  permutations. Repeated rows copy the same pooled waveform.
- `cross-session`: twelve batches, one complementary pair for each of six
  session pairs. Each batch combines 100 records from each session.
  Repetitions use different session means for the same image. At coverage
  200 the reference still uses single-session means.

```bash
python -m montagebridge score-repeats --design pooled-copies --coverage 150 --predictions runs/p1.npz runs/p2.npz runs/p3.npz runs/p4.npz runs/p5.npz runs/p6.npz --labels labels/p1.json labels/p2.json labels/p3.json labels/p4.json labels/p5.json labels/p6.json
```

For the pooled 200-image reference, use the ordinary `score` command on
the original batch. For the single-session 200-image reference, use
`score-repeats --design cross-session --coverage 200` with all twelve batches.

The repeated-query scorer checks label multiplicities and complementary coverage, then
averages hits within each participant before computing the cohort mean.
It consumes prepared batches; the score files cannot establish trial
provenance or matched trial-count histograms. Use `score` for the main
pooled protocol, which requires each candidate exactly once per person.
