# MontageBridge

**Test-Time Neural Response Harmonization for Cross-Dataset EEG-to-Image Retrieval**

[Paper (PDF)](https://arxiv.org/pdf/2612.45107) · [arXiv:2612.45107](https://arxiv.org/abs/2612.45107)

The same image can evoke EEG responses that differ in timing and spatial
pattern across participants and recording systems. MontageBridge estimates
one correction from a participant's unlabeled EEG batch and applies it to
each waveform **before encoding**. Five coefficients adjust sampling times
and four mix channels. All neural weights stay frozen at test time.

[Quick start](#quick-start) · [How it works](#how-it-works) · [EEG maps](#posterior-eeg-maps) · [Results](#results) · [Reproduction guide](docs/reproduction.md) · [Redraw the figures](#redraw-the-figures)

![Cross-dataset retrieval between THINGS-EEG2 and Alljoined. In the illustrated example, waveform correction before encoding moves the viewed image from second to first place.](docs/media/teaser.png)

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

![MontageBridge architecture: source training of the retriever and batch-conditioned waveform corrector (BWC), followed by frozen target inference with statistical STAGE.](docs/media/architecture.png)

1. **Align each record.** A [source-trained transform](montagebridge/encoder.py) adjusts timing per
   record and normalizes the waveform. This is the common input to both
   conditions in the comparison below.
2. **Pool descriptors, not waveforms.** The batch-conditioned waveform
   corrector (BWC) averages 271 signal statistics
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

### Posterior EEG maps

![Posterior EEG maps from 0 to 696 ms: target input, target after BWC, and the measured source cohort response to the same images.](docs/media/posterior_reference.gif)

Each row shows one transfer direction. The first two columns show the
target cohort's EEG after per-record alignment and after BWC. The **source
reference** shows EEG recorded from a different group of participants
viewing the same 200 images. It is shown for comparison only and does not
enter adaptation. All maps use the same time grid and color scale. We
average the 200 responses per participant, then weight participants equally.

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
positions, target and source mean waveforms, and cumulative hit counts
at ranks 1–20 for each direction. Target arrays list the condition
without BWC first. For each
rank, divide hits by the number of participants times 200 to recover
the hit rate. The [map renderer](docs/media/posterior.py) interpolates
only inside the sampled region and uses a shared inverse hyperbolic
sine color scale to show both small and large differences.

```bash
python -m pip install "Pillow>=10.1"
python docs/media/render.py
```

This redraws the EEG maps and the retrieval animation from aggregate data
without downloading EEG, gallery images or model weights.
