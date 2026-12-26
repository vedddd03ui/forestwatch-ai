# Model card — ForestWatch U-Net
**Status: MODEL UNTRAINED. No checkpoint exists in this repository. No metrics have been measured.** Replace this section with measured values (from `outputs/evaluation/*.json`) only after a real run.

- **Architecture**: U-Net (Ronneberger et al. 2015), depth/base channels from `config/model.yaml` (recommended 4 / 32; CPU smoke config 3 / 8), BatchNorm + ReLU, transposed-conv upsampling, 1 logit channel. Trained from scratch (no pretrained weights; ImageNet RGB weights do not fit 8 multispectral channels).
- **Input**: 8 channels — B02, B03, B04, B08, B11, B12 (reflectance/0.6, clipped) + scaled NDVI + scaled NBR, 10 m. Spec stored in checkpoints and enforced at load.
- **Labels**: ESA WorldCover "Tree cover" (weak, tree cover not forest). Valid-label mask excludes nodata.
- **Training config**: masked BCE (pos_weight = neg/pos clipped to [1, 20]) + Dice (weight 0.5); AdamW lr 1e-3 wd 1e-4; ReduceLROnPlateau on val forest IoU; early stopping; seed 42; flips/rot90 augmentation.
- **Splits**: geographic blocks (128 px) assigned to train/val/test with a pixel buffer; for generalisation evidence use a separate region (`--role test-only`).
- **Training data policy**: only Sentinel-2 scenes acquired within the WorldCover label year (± configurable tolerance, default 0) are used; others are excluded and listed in the dataset metadata. Imagery dates and the label period are recorded in the dataset metadata inside every checkpoint.
- **Evaluation tiers (never interchangeable)**
  * **A – weak-label agreement**: predictions vs WorldCover-derived labels, e.g. the validation split (also used for checkpoint selection).
  * **B – spatially held-out weak-label agreement**: held-out geographic test blocks, or a separate region (`--role test-only`), still scored against WorldCover-derived weak labels. Geographic separation does **not** make it independent validation.
  * **C – independent reference comparison (limited)**: candidate loss vs temporally *eligible* Hansen annual loss (`docs/methodology.md`). Hansen is independent of the training labels but annual, 30 m and defined differently, so this is agreement with a partial reference. True independent validation (field/photo-interpreted, temporally matched samples) has **not** been done.
  Segmentation metrics (A/B: precision, recall, F1, IoU, confusion matrix) and candidate-loss metrics (C) are saved in separate files, each with an `evaluation_tier` field.
- **Intended use**: screening for candidate tree-cover loss in small AOIs for analyst review; education.
- **Prohibited interpretations**: confirmed deforestation, legal/enforcement evidence, carbon accounting, area statistics for reporting, any use outside the training region/season/sensor without re-validation.
- **Known limitations**: see `docs/limitations.md`.
