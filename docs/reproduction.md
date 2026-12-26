# Reproducing the prepared-feature pipeline

Start with [data preparation and RPA training](preparation.md) to produce
the **preprocessed EEG and source-adapted visual features** used below.
The `train` command trains the EEG encoder (including per-record timing), builds
four source prototype maps, trains a fresh nine-output BWC with the encoder
frozen, and performs statistical STAGE retrieval. To skip training, use the
[reference checkpoints and projected galleries](evaluation.md).
Downloads are separate. The commands cover the main pooled protocol.
See [sources and dependencies](third_party.md).

## Local check

Use Python 3.11 in a fresh environment. From the project root:

```bash
python -m pip install -r requirements.txt
python -m montagebridge smoke
python -m unittest discover -s tests -v
```

The CPU demo generates synthetic tensors, checks exact identity at
initialization, updates the BWC once and runs 16-by-16 retrieval with
full-width features. Expect `PASS`, not an accuracy estimate. The small
demo does not relax the official data checks in `train`, `predict` or `score`.

## Data boundary

Prepare one source TRAIN directory and one opposite-cohort TEST directory
per direction. Use `eeg2` for THINGS-EEG2 (10 people), `alljoined` for
Alljoined (20). The example paths below are relative to the project root.

```text
data/eeg2_train/
    manifest.json
    visual.npy
    s01.npy
    s01.json
    ... through s10
data/alljoined_test_from_eeg2/
    manifest.json
    visual.npy
    s01.npy
    s01.json
    ... through s20
labels/alljoined.json
```

For reverse transfer use `data/alljoined_train`, `data/eeg2_test_from_alljoined`
and `labels/eeg2.json`. Train the RPA visual branch separately for each
source. Reuse that source's frozen visual model for the gallery, not a
model fitted on the target. The two directions do not share learned weights.

| File | TRAIN | TEST |
|---|---|---|
| `visual.npy` | `[16540,1024]` | `[200,1024]` |
| `sNN.npy` | `[16540,17,175]` | `[200,17,175]` |
| `manifest.json` image order | shared by EEG and visual rows | **gallery only** |
| `sNN.json` image order | required, must match visual rows | omit |

Arrays must be native float32 NumPy arrays, not pickled objects. Use
one-based two-digit participant filenames and zero-based gallery indices.
`visual.npy` contains unit-length RPA image embeddings, **not** the ridge
predictions and not raw patch tokens. Never place target pairings in the
prediction directory. `score` alone opens the separate label file.

Example metadata below uses short lists for readability. Replace every
short list with the full official sequence. A name must uniquely identify
an image, not just its category.

```json
{"dataset":"eeg2","split":"train","visual_source":"eeg2","image_ids":["image_A","image_B"]}
```

```json
{"dataset":"alljoined","split":"test","visual_source":"eeg2","image_ids":["candidate_0","candidate_1"]}
```

Each participant's `sNN.json` lists the names in **that file's actual
axis order**. The loader permutes to the order below; a missing or duplicate
axis is an error. Select exactly these axes by each participant's metadata
before export. Do not pad missing channels.

```json
{
  "sample_rate": 250,
  "start_ms": 0,
  "channels": ["P7","P5","P3","P1","Pz","P2","P4","P6","P8","PO7","PO3","POz","PO4","PO8","O1","Oz","O2"],
  "image_ids": ["image_A","image_B"]
}
```

Use the first 175 samples after stimulus onset at 250 Hz, one accepted
trial mean per participant and image. For pooled TEST, average over all
accepted repetitions across sessions (weight session means by their
individual trial counts). Source TRAIN also uses image means. The reference
EEG2 inputs use previously processed UBP data, with 63-axis MVNN upstream
of named-axis selection. That upstream fit scope has not been independently
verified. Alljoined uses unit conversion, FIR resampling, average reference
over the selected 17 axes, prestimulus baseline correction and accepted
repeat averaging, without additional MVNN. The loader cannot verify the
provenance of arrays, the true splits or prior transforms from metadata
alone. Matching axis names is not equivalent to matching signal spaces.

Labels example: `indices[p][i]` is the column of the correct gallery image
for row `i` of participant `p+1`. Use one row per participant in filename
order and the exact `gallery_ids` sequence from the TEST manifest.
The pooled scorer requires every row to be a permutation of `0..199`.

```json
{"target":"alljoined","gallery_ids":["candidate_0","candidate_1"],"indices":[[1,0],[0,1]]}
```

## Run the two directions

For inference from a checkpoint with its projected gallery, the three
training configurations and repeated-query scoring, see the
[evaluation examples](evaluation.md).

Train both source fits before opening target data. Only use `--device cuda`
with an appropriate local PyTorch installation and an authorized device.
CPU is the default. The fixed full-cohort schedule is expensive. `train`
stores the final fit only, not resumable optimizer state. Existing output
files are rejected; use a new run directory for new inputs.

```bash
python -m montagebridge train --source eeg2 --data data/eeg2_train --output runs/eeg2.npz --device cuda
python -m montagebridge train --source alljoined --data data/alljoined_train --output runs/alljoined.npz --device cuda
```

Both inference arms retain A0, the encoder, prototypes and statistical
STAGE. `--front none` bypasses BWC only. Inference is on CPU and rebuilds
all batch statistics for each target participant. There are no target
training examples or weight updates. Rankings are transductive, not online.

```bash
python -m montagebridge predict --model runs/eeg2.npz --data data/alljoined_test_from_eeg2 --front bwc --output runs/aj_bwc.npz
python -m montagebridge predict --model runs/eeg2.npz --data data/alljoined_test_from_eeg2 --front none --output runs/aj_none.npz
python -m montagebridge predict --model runs/alljoined.npz --data data/eeg2_test_from_alljoined --front bwc --output runs/e2_bwc.npz
python -m montagebridge predict --model runs/alljoined.npz --data data/eeg2_test_from_alljoined --front none --output runs/e2_none.npz
```

```bash
python -m montagebridge score --predictions runs/aj_bwc.npz --labels labels/alljoined.json
python -m montagebridge score --predictions runs/aj_none.npz --labels labels/alljoined.json
python -m montagebridge score --predictions runs/e2_bwc.npz --labels labels/eeg2.json
python -m montagebridge score --predictions runs/e2_none.npz --labels labels/eeg2.json
```

Each prediction NPZ contains `scores` (people by 200 by 200, log transport
mass), `codes` (people by 9, zeros when bypassed), `source_seed`, `front`, `target` and
`gallery_ids`. Sort scores descending with stable ties in gallery order.
The scoring command prints JSON with per-person and macro-average Top-1
and Top-5 in percent. Model NPZs store named encoder and BWC tensors,
source phase moments, the descriptor reference and four ridge maps. Use
`montagebridge.data.load_model` to load this format. No conversion of
external or private checkpoints is required by the smoke test.

## Fixed training and inference settings

| Part | Reference settings |
|---|---|
| RPA visual teacher | H/14 layer-11 patch features, source-trained RPA visual and EEG adapters; 25 epochs, batch 512, patch chunks 32, AdamW 0.0005, betas 0.9/0.995, decay 0.05, cosine schedule, gradient norm cap 1, seed 2025 |
| EEG encoder | Seed 2025, order/pair/augmentation generators 2936/4736/3836, AdamW 0.0003, betas 0.9/0.995, decay 0.01, batch 512, cosine schedule, 40 epochs, gradient norm cap 1 |
| Source regression | Per-image mean of normalized source EEG views; centered ridge per view with penalty 0.01 times mean diagonal of visual covariance; descriptor standard deviation floor 0.05 |
| BWC | Seed 3201, perturbation generator 3278, fixed basis seed 3201; 6 epochs, AdamW 0.0001, decay 0.01, gradient norm cap 1, final epoch only |
| Statistical STAGE | Coordinate moment calibration, three full-width soft Procrustes iterations, regularization 0.1, uniform entropic transport with epsilon 0.035 and zero gradient steps |

Each encoder epoch covers all 16,540 images for each source participant.
Another source participant supplies the same image identities for style
transfer and phase consistency. A0 is per-record, learned with the encoder.
Phase moments are then computed on source TRAIN and frozen. The release
recomputes teacher views in the training loop rather than storing a large
teacher cache. BWC uses 83 updates per person per epoch, including the
140-query tail. Its 200-image context wraps around the permutation and
never overlaps the current query set. Only the simulator uses 41 inputs
(10% identity); the estimator predicts nine. The global shift is bounded
at +/-10 samples, independent of dilation and local deformation. The
regularizer divides squared code length by 41.

Use the final checkpoints, not TEST-selected variants. This is a portable
implementation of the prepared-feature route. The paper's results come
from historical training and evaluation, not a rerun of this distribution.
Synthetic checks do not establish full-cohort accuracy or identical training
trajectories across devices and numerical libraries.

## Validation scope

With the two reference checkpoints, `predict` and `score` reproduced the
archived scores and full candidate rankings for all 6,000 pooled queries
from 30 participants. This checks inference from the fitted models;
the training runs were not repeated for the release.

The local CPU smoke check and unit tests passed with Python 3.11,
PyTorch 2.1.0 (CPU), NumPy 1.26.4, SciPy 1.15.2 and threadpoolctl 3.1.0.
The unit tests cover channel selection, split checks, disjoint episodes,
identity and gradients, source statistics, checkpoint round-trip, transport,
permutation behavior and scoring. They do not require the historical code.

Separate synthetic comparisons against the research implementation used
the same CPU environment plus POT 0.9.6.post1 on the reference side:

| Check | Observed difference on the fixture |
|---|---|
| Per-record alignment, descriptors, simulated disturbance, BWC, four EEG views | Maximum absolute error 0 |
| Paired encoder objective, evaluation mode | Absolute error 0 |
| BWC objective and parameter gradients | Loss error 0; maximum absolute gradient error below 7.46e-9 |
| Statistical STAGE, 20 by 32 and 200 by 1024 input matrices | Maximum absolute log-score error 0; no candidate-order differences |

For the last check, use two CPU threads and `torch.manual_seed(610)`.
For `(n,d)` equal to `(20,32)` then `(200,1024)`, draw query and gallery
in sequence with `torch.nn.functional.normalize(torch.randn(n,d))`.
Pass each pair to `montagebridge.stage.stage`. The reference normalizes
the inputs again in float32 and runs alignment and readout without
gradient steps. The final fixture compares all 40,000 scores, including
the solver's numerical restarts. These are checks on fixed synthetic
examples, separate from the checkpoint evaluation above.
