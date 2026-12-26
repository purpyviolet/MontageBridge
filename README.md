# MontageBridge

**Test-Time Neural Response Harmonization for Cross-Dataset EEG-to-Image Retrieval**

An EEG decoder trained on one recording system can miss a response peak when
it lands in a different time window on another system. MontageBridge adjusts
the waveform **before** the encoder pools it. One participant's unlabeled
batch supplies nine coefficients, shared across records. Each record keeps
its own waveform, and all neural weights stay frozen at test time.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Reproduction guide](docs/reproduction.md) · [Redraw the figures](#redraw-the-figures)

![Posterior EEG responses before and after BWC, their difference, and synchronized Oz traces for both transfer directions.](docs/media/posterior_time.gif)

**Reading the animation.** From left to right, the maps show the input to the
batch-conditioned waveform corrector (BWC) after per-record alignment, its
output, and their difference (input minus output). Colors show normalized
model values on the same scale across all 17 posterior channels. The cursor
follows the response at Oz from 0 to 696 ms: blue before correction and
green after. Each row averages 200 queries per participant, then averages
participants. [View Oz alone with separate vertical scales.](docs/media/waveforms.gif)

## Quick start

From the project root in a fresh Python 3.11 environment, run the CPU demo:

```bash
python -m pip install -r requirements.txt
python -m montagebridge smoke
```

The demo uses synthetic signals, runs one source-side correction update and
checks a 16-by-16 retrieval problem. It requires no GPU or data download.
Run `python -m unittest discover -s tests -v` for the [pipeline tests](tests/test_pipeline.py).

**Reproduce the main results.** [Download both checkpoints and their galleries (96.5 MB)](https://github.com/purpyviolet/MontageBridge/releases/download/weights-v1/MontageBridge-weights.zip).
Extract the archive in the project root, then follow the
[inference and scoring examples](docs/evaluation.md). You need prepared
target EEG for prediction and labels for scoring. No training or external
visual features are needed for these two galleries.

## Data and training

- **THINGS-EEG2:** [UBP's 250 Hz whitened EEG](https://huggingface.co/datasets/Haitao999/things-eeg/tree/main/Preprocessed_data_250Hz_whiten).
- **Alljoined:** [official Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M/tree/main).
  Use the raw EDF files and each participant's `stim_order.parquet`.
- **Training only:** [THINGS images](https://huggingface.co/datasets/Haitao999/things-eeg/tree/main/Image_set)
  and [frozen CLIP ViT-H/14 weights](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/blob/main/model.safetensors).

Follow [data preparation and training](docs/preparation.md) to convert EEG
for the released checkpoints or train a new source model. The repository
includes [RPA training and feature export](montagebridge/rpa.py). No external
RPA code, RPA checkpoint or precomputed visual bank is required.
For prepared inputs, see the [training and evaluation commands](docs/reproduction.md).

### Use the corrector on its own

The [corrector](montagebridge/bwc.py) takes an aligned batch of shape
`[records, channels, samples]`. The following check needs neither a dataset
nor a checkpoint. The last layer starts at zero, so the untrained corrector
leaves the input unchanged.

```python
import torch
from montagebridge.bwc import BWC, normalize

torch.manual_seed(0)
x = normalize(torch.randn(200, 17, 175))  # synthetic, already aligned
corrector = BWC().eval()
with torch.no_grad():
    corrected, code = corrector(x)
assert code.shape == (9,)                # one code for the entire batch
torch.testing.assert_close(corrected, x)
print(corrected.shape, code.shape)
# torch.Size([200, 17, 175]) torch.Size([9])
```

By default, `corrector(x)` estimates the code from `x` and applies it to
each row of `x`. To separate those roles, `corrector(x[:100], context=x)`
uses all 200 records to estimate the same code but returns only the first
100 corrected waveforms. The [retrieval step](montagebridge/retrieval.py)
still ranks the full batch together.

The [data loader](montagebridge/data.py) orders 17 named posterior channels
sampled at 250 Hz over the first 700 ms after stimulus onset. Each target
batch contains records from **one** participant.

## How it works

1. **Align each record.** A [source-trained transform](montagebridge/encoder.py) adjusts timing per
   record and normalizes the waveform. This is the common input to both
   conditions in the comparison below.
2. **Pool descriptors, not waveforms.** BWC averages 271 signal statistics
   per participant. A small network maps their source-standardized mean to
   five timing coefficients and four channel-mixing coefficients.
3. **Correct each waveform separately.** A shift, a dilation and three
   local deformations set the sampling times. A low-rank residual mixes
   channels. Both operations use the same code for all queries in the batch.
4. **Rank the gallery.** A frozen encoder fuses three temporal windows.
   [Statistical STAGE](montagebridge/stage.py) jointly matches the fused embeddings to the 200 image
   prototypes. Adaptation resets for the next participant.

**Why train on disjoint images?** During [source training](montagebridge/training.py), two image sets
share a simulated distortion. One set supplies the correction; retrieval
on the other supplies the learning signal. A correction that depends on
the particular images in the first set is less useful on the second.
The simulator has 41 parameters; the deployed corrector predicts only nine.

## Results

These are the paper's results. Each row compares the same source fit and
statistical STAGE matcher, with and without BWC. Accuracies are participant
means over 200-way retrieval.

| Source → target | Participants | Top-1, STAGE | Top-1, + BWC | Top-5, STAGE | Top-5, + BWC |
|:--|--:|--:|--:|--:|--:|
| THINGS-EEG2 → Alljoined | 20 | 10.40% | **16.30%** | 25.83% | **36.15%** |
| Alljoined → THINGS-EEG2 | 10 | 8.15% | **24.10%** | 27.00% | **52.45%** |

![Cumulative retrieval accuracy from rank 1 to rank 20 for statistical STAGE with and without BWC.](docs/media/retrieval.gif)

Top-1 improved for 16 of 20 Alljoined participants and all 10 THINGS-EEG2
participants. Across three paired training seeds, the mean Top-1 gains
were **5.53 ± 0.42** and **14.68 ± 1.23** percentage points, respectively
(mean ± sample standard deviation). The table shows the paper's reference
run, included in those three seeds.

**Protocol.** Each target query averages one image's trials across sessions.
The corrector and matcher use the full unlabeled query batch, so inference
is transductive. Target training data and query-to-image labels are not
inputs to adaptation. The seed comparison measures training variability
on the same official test cohorts.

## Redraw the figures

The [cohort summaries](docs/media/cohorts.json) contain the 17 channel
positions, mean waveforms and cumulative hit counts at ranks 1–20 for
each direction. Arrays list the condition without BWC first. For each
rank, divide hits by the number of participants times 200 to recover
the hit rate. The [map renderer](docs/media/posterior.py) interpolates
only inside the sampled region and uses a shared inverse hyperbolic
sine color scale to show both small and large differences.

```bash
python -m pip install "Pillow>=10.1"
python docs/media/render.py
```

This redraws all three animations from aggregate data without downloading EEG,
gallery images or model weights.
