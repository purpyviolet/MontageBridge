# From public data to MontageBridge

For the pooled results choose **one** route. [Checkpoint inference](#checkpoint-inference)
uses only target TEST EEG, metadata and our released model/gallery pair.
[Training from scratch](#training-from-scratch) learns both RPA adapters,
the fused EEG encoder and BWC. Only the pretrained image backbone stays frozen.
Use new output directories for each route and seed. Run commands from the
repository root in Python 3.11.

## Downloads

Keep the original directory structure under the local paths below.

| Input | Files | Local root |
|---|---|---|
| [THINGS-EEG2 from UBP](https://huggingface.co/datasets/Haitao999/things-eeg/tree/main/Preprocessed_data_250Hz_whiten) | `sub-01` through `sub-10`, `train.pt` for source training or `test.pt` for target evaluation | `data/ubp/Preprocessed_data_250Hz_whiten` |
| [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M/tree/2596eb5cc116a4d2254370f96549752b5ac8747b) | `raw_eeg/sub-NN/session_SS/block_BB/*.edf` and `preprocessed_eeg/sub-NN/stim_order.parquet`, participants 01-20, sessions 01-04, blocks 05-19 for TRAIN or 01-04 for TEST | `data/aj` |
| [THINGS image set](https://huggingface.co/datasets/Haitao999/things-eeg/tree/main/Image_set) | Original `training_images` and `test_images` directories, not `Image_set_Resize` or `Image_feature` | `data/ubp/Image_set` |
| [LAION ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/blob/main/model.safetensors) | Hugging Face `model.safetensors`, not the OpenCLIP-format file | `weights/model.safetensors` |

The last two rows are needed only to train and evaluate new models. H/14
file SHA-256: `036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d`.
The EEG2 files contain pickled NumPy objects. Use `--trust-ubp` only for
trusted original files. Download external materials under their
[respective terms](third_party.md).

Install the base requirements and, for Alljoined, the EDF and Parquet readers:

```bash
python -m pip install -r requirements.txt
python -m pip install "mne==1.9.0" "pandas>=2,<3" pyarrow
```

## Checkpoint inference

Extract the [checkpoint archive](evaluation.md) into the repository root.
For EEG2 to Alljoined run the first command; for the reverse run the second.
These commands read the candidate order from the released galleries.

```bash
python -m montagebridge.prepare alljoined test --root data/aj --gallery weights/eeg2_gallery.npz --output data/alljoined_test_from_eeg2 --labels labels/alljoined.json
python -m montagebridge.prepare eeg2 test --root data/ubp/Preprocessed_data_250Hz_whiten --trust-ubp --gallery weights/alljoined_gallery.npz --output data/eeg2_test_from_alljoined --labels labels/eeg2.json
```

Continue with [predict and score](evaluation.md#inference-with-a-checkpoint-and-a-projected-gallery).
Skip RPA, CLIP and all training commands.

## Training from scratch

Use a compatible PyTorch/torchvision pair for your device. The examples
use CUDA; `--device cpu` is also supported. Install the image dependencies:

```bash
python -m pip install torchvision Pillow "transformers==4.51.2" safetensors
```

**1. Prepare the source EEG.** For one direction, run only that source's
TRAIN commands throughout. Both directions use the same image identities.
The converter checks the ordered image names against the reference split.

```bash
python -m montagebridge.prepare eeg2 train --root data/ubp/Preprocessed_data_250Hz_whiten --trust-ubp --images data/ubp/Image_set --output data/eeg2_train
python -m montagebridge.prepare alljoined train --root data/aj --images data/ubp/Image_set --output data/alljoined_train
```

**2. Extract frozen image features once.** The training patch array takes
about 20.2 GiB on disk. The reader memory-maps it during training. RGB
images are resized to a shorter edge of 224 (bicubic), center-cropped to
224 by 224 and CLIP-normalized. Keep the 256 patch tokens after block 11
(one-based), excluding CLS and without post-layer normalization. The result
is float32 `[N,1280,16,16]`. This cache is independent of EEG and seeds.

```bash
python -m montagebridge.rpa extract --split train --images data/ubp/Image_set --weights weights/model.safetensors --output data/patch_train --device cuda
```

**3. Fit a new RPA teacher per source.** The EEG projection, residual
patch adapter and contrastive temperature start from fresh parameters.
Each epoch shuffles participants, then all 16,540 images per participant.
Each batch uses one participant and distinct images. The two branches learn
by symmetric contrastive cross-entropy over the whole batch, including
the final partial batch. Epoch 25 supplies the visual adapter and the
normalized `[16540,1024]` training `visual.npy`. The temporary RPA EEG
projection is not the fused EEG encoder.

```bash
python -m montagebridge.rpa fit --source eeg2 --data data/eeg2_train --patches data/patch_train --adapter runs/eeg2_rpa.npz --device cuda
python -m montagebridge.rpa fit --source alljoined --data data/alljoined_train --patches data/patch_train --adapter runs/alljoined_rpa.npz --device cuda
python -m montagebridge train --source eeg2 --data data/eeg2_train --output runs/eeg2.npz --device cuda
python -m montagebridge train --source alljoined --data data/alljoined_train --output runs/alljoined.npz --device cuda
```

**4. Prepare the opposite TEST cohort and gallery.** Extract the 200
candidate images once. `export` applies the matching source adapter to
those images and writes `[200,1024]` normalized features. It reads no
target EEG or labels. The released projected prototypes belong only to
their original checkpoints; a new fit uses `visual.npy` instead.

```bash
python -m montagebridge.rpa extract --split test --images data/ubp/Image_set --weights weights/model.safetensors --output data/patch_test --device cuda
python -m montagebridge.prepare alljoined test --root data/aj --images data/ubp/Image_set --output data/alljoined_test_from_eeg2 --labels labels/alljoined.json
python -m montagebridge.prepare eeg2 test --root data/ubp/Preprocessed_data_250Hz_whiten --trust-ubp --images data/ubp/Image_set --output data/eeg2_test_from_alljoined --labels labels/eeg2.json
python -m montagebridge.rpa export --source eeg2 --data data/alljoined_test_from_eeg2 --patches data/patch_test --adapter runs/eeg2_rpa.npz --device cuda
python -m montagebridge.rpa export --source alljoined --data data/eeg2_test_from_alljoined --patches data/patch_test --adapter runs/alljoined_rpa.npz --device cuda
```

Continue at `predict` in [Run the two directions](reproduction.md#run-the-two-directions).
Do not pass `--gallery` to predictions with new fits. For another
[seed pair](evaluation.md#training-seeds-table-s4), supply the same source
`--seed` to `prepare`, `fit`, `train` and `export`, and change all outputs,
including the labels path. Only the two patch directories can be reused as-is.

## EEG preprocessing

The [converter](../montagebridge/prepare.py) produces one float32 array
per participant. Rows are image means, with 175 samples from onset through
696 ms at 250 Hz. Select by name, in order:
`P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2`.

- **EEG2.** Use UBP's 63-channel MVNN data. Check `img`, `ch_names`
  and the final 250 time stamps. The EEG array already starts at onset
  even when `times` contains an earlier baseline. Cast to float32 before
  averaging 4 TRAIN or 80 TEST repetitions. Select the 17 axes and samples
  `0:175`. Do not shift by another 50 samples, re-reference or whiten again.
- **Alljoined.** Read only the EDF directly inside each block. Use the
  `stim_train` or `stim_test` EDF annotation and its numeric image code,
  not JSON marker position or the ordinal of a planned trial. Sort the
  partition's unique `stim_order.parquet` image codes numerically and
  check category names against the ordered THINGS filenames. This uses
  actual triggers even when a planned event is missing. Ignore oddballs.
  Round onsets to the nearest 256 Hz sample, keep the first visual event
  at each sample and discard epochs crossing run boundaries. Ignore the
  historical `dropped` flag. Read calibrated microvolts at offsets
  `-51:257`, then prepend 77 zeros to put onset at native index 128.
  Resample by 125/128 with a 2,561-tap Kaiser FIR (beta 5, cutoff 1/128
  of Nyquist), retaining resampled indices `100:300`. Subtract the mean
  across the 17 channels at each time, then subtract each channel's
  25-sample prestimulus mean. Retain the 175 post-onset samples. Average
  all retained trials per image across sessions, weighting each trial
  equally. No additional whitening or bandpass is applied. The reference
  cohort contains 1,335,429 TRAIN and 324,243 TEST trials.

For TEST the converter emits pooled rows in gallery order and writes
the corresponding indices separately to `--labels`. Prediction reads
neither the scoring file nor per-query image IDs. See the
[array and manifest contract](reproduction.md#data-boundary) for other loaders.

## Checks

`python -m unittest discover -s tests -v` exercises both preprocessing
paths and the RPA objective on synthetic inputs. On fixed CPU examples,
the event-aligned resampling, adapter outputs, loss and gradients matched
the research implementation. The [checkpoint comparison](reproduction.md#validation-scope)
uses previously prepared EEG. A complete retraining and evaluation from
the public downloads has not been rerun with these conversion commands.
