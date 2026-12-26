# Sources and distribution boundaries

This package contains the MontageBridge EEG pipeline. It does not include
third-party source trees, original dataset files, images, patch banks,
third-party weights, or the upstream visual-adapter implementation.
Obtain and use external materials under their own terms. The separate
[checkpoint release](evaluation.md) contains our trained EEG models and
the 200 projected prototypes for each transfer direction. No license for
the project or for any external material is selected by this note.

## Scientific provenance

- **THINGS-EEG2:** Gifford et al., *A Large and Rich EEG Dataset for Modeling
  Human Visual Object Recognition*, NeuroImage, 2022.
- **Alljoined:** Xu et al., *Alljoined-1.6M: A Million-Trial EEG-Image
  Dataset for Evaluating Affordable Brain-Computer Interfaces*,
  arXiv:2508.18571.
- **RPA:** Jin et al., *Residual Patch-Token Adapter for Image Retrieval
  from EEG and MEG*, arXiv:2609.31698. This code expects its adapted
  visual embeddings. It does not implement or redistribute RPA.
- **Multi-window encoding:** related to Jiang et al., *Subject-Aware
  Multi-Granularity Alignment for Zero-Shot EEG-to-Image Retrieval*,
  arXiv:2604.17782. The fused encoder here is the project's paired-source
  network, not the native SAMGA model.
- **Population prototypes:** related to Zuo et al., *CHORUS: Cross-Subject
  Harmonization via Population Relay for Unseen Subjects in Brain Visual
  Decoding*, arXiv:2611.24364. Here a source-only ridge map predicts mean
  EEG views; this is not a native CHORUS baseline.
- **Statistical STAGE:** Zou et al., *Structured Test-Time Adaptation
  with Global Entropic Soft-coupling for Cross-Subject Brain-to-Image
  Retrieval*, arXiv:2611.29538. `stage.py` implements the statistical
  alignment and transport readout only. Coordinate moment matching relates
  to SCORE (Cui et al., arXiv:2608.19134). Neither a trainable test-time
  adapter nor a separate SCORE implementation is bundled.

## Software dependencies

Install the external packages listed in `requirements.txt` separately.
NumPy handles arrays, linear algebra and checkpoints. SciPy provides
log-sum-exp and a dual optimizer. PyTorch provides the neural layers,
training and distance calculations. `threadpoolctl` bounds CPU parallelism
for the command-line runs. The optional media redraw script requires
Pillow. These libraries are not vendored. The original transport reference
used Python Optimal Transport (POT); the portable solver uses NumPy/SciPy
and does not need POT or the original STAGE package at runtime.
