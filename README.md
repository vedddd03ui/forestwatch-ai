# 🌲 ForestWatch AI

Sentinel-2 based **potential forest cover loss** detection: a PyTorch U-Net segments tree cover on two or more dates, the masks are compared, and georeferenced *candidate* loss polygons (hectares / km²) are shown on an interactive map and exported as GeoJSON, CSV and GeoTIFF.

> **Release v0.2 - status (honest summary)**
> * Model: **implemented but UNTRAINED** (no checkpoint is shipped; operational inference refuses missing, untrained, incompatible or synthetic-data checkpoints).
> * Satellite integration: **implemented, live access UNVERIFIED** (the development sandbox blocks all STAC hosts; see `docs/stac_assumptions.md` for what is documented vs assumed).
> * Tests: **99 offline tests pass** (also with Affine 2.4.0); they use synthetic fixtures and say nothing about model accuracy.
> * Real-data pipeline: **not yet run**. Independent scientific validation: **not completed**. Public deployment: **not completed**. Windows: documented, **not executed**.
> Outputs are *potential forest cover loss candidates*, never confirmed deforestation. See [docs/limitations.md](docs/limitations.md) and [RELEASE_NOTES.md](RELEASE_NOTES.md).

## Problem and motivation
Tree cover loss is expensive to monitor by field survey. Open Sentinel-2 imagery (10 m, ~5-day revisit) enables screening of an area for candidate loss that analysts can then inspect. Intended users: students, researchers and conservation analysts who want a transparent, reproducible starting point — not an enforcement or legal tool.

## Features
- STAC search (Planetary Computer primary, Element84 Earth Search fallback), per-scene metadata, windowed reads (no full-tile downloads), reflectance conversion with processing-baseline offset handling.
- SCL-based cloud/shadow/nodata masking with configurable dilation; strict alignment checks.
- Temporal compatibility policy: training imagery must fall in the WorldCover label year (configurable tolerance); mismatches are excluded and recorded unless explicitly allowed.
- Hansen annual loss is used only for calendar years lying entirely between the two acquisitions; ambiguous years are excluded and evaluation is reported *unavailable* when no year qualifies.
- Three separate evaluation tiers (weak-label agreement, spatially held-out weak-label agreement, limited independent reference comparison) - see `docs/validation.md`.
- U-Net (8 input channels: B02, B03, B04, B08, B11, B12 + NDVI + NBR), masked BCE+Dice loss, class-imbalance weighting, geographic block split with spatial buffer, early stopping, checkpoints with feature-spec validation.
- Candidate loss = earlier forest AND NOT later forest (valid in both), optional temporal persistence, minimum mapping unit, polygons with areas from the real grid geometry.
- Streamlit dashboard: overview, map with layer control/legend/popups, date comparison, analysis charts, exports, AOI/config builder, limitations. Empty states instead of fake data.
- Refuses missing, incompatible, untrained or synthetic-data checkpoints for operational inference.

## Architecture
```mermaid
flowchart LR
  A[STAC catalogue] --> B[Scene selection] --> C[Cloud / shadow masking] --> D[Preprocessing & features]
  D --> E[U-Net forest segmentation] --> F[Multi-date comparison] --> G[Candidate extraction & MMU filter]
  G --> H[Area calculation] --> I[Interactive map] & J[GeoJSON / CSV / GeoTIFF]
```
More in [docs/architecture.md](docs/architecture.md).

## Data sources (details and licences: [docs/data_sources.md](docs/data_sources.md))
Sentinel-2 L2A (imagery) · ESA WorldCover 2021 (weak training labels, CC BY 4.0) · Hansen/UMD Global Forest Change (contextual loss reference, CC BY 4.0). None are redistributed in this repository.

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-full.txt && pip install -e . --no-deps   # Python >= 3.10, tested on 3.12 (Linux)
```
Windows PowerShell instructions: [docs/windows_setup.md](docs/windows_setup.md).
`requirements.txt` alone (no torch / STAC clients) is enough to run the dashboard as a viewer.

## Usage (real-data workflow — run on a networked machine)
```bash
python scripts/check_data_access.py --catalog configured          # 1. verify catalogue access
python scripts/download_data.py --dry-run                         # 2. list scenes
python scripts/download_data.py --labels --hansen                 # 3. download AOI windows + labels
python scripts/prepare_dataset.py --observations data/kudremukh_demo/observations \   # only 2021-dated scenes enter training
   --labels data/kudremukh_demo/labels/worldcover.tif --out data/kudremukh_demo/dataset.npz
python scripts/train_model.py --dataset data/kudremukh_demo/dataset.npz --out-dir models/run1   # GPU recommended
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/kudremukh_demo/dataset.npz            # tier B (weak labels)
python scripts/run_inference.py --observations data/kudremukh_demo/observations --checkpoint models/run1/best.pt
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/kudremukh_demo/dataset.npz \
   --candidate-tif outputs/kudremukh_demo/candidate_loss.tif --hansen-tif data/kudremukh_demo/labels/hansen_lossyear.tif   # tier C, eligible years only
streamlit run app.py
python -m pytest            # offline tests;   python -m pytest -m network   # live-data tests
```
A smaller first run: `examples/example_config.yaml` + `config/model_cpu.yaml` (see `examples/sample_commands.md`). The single training dataset covers one small AOI, so a model trained this way should additionally be tested on a **separate region** (`prepare_dataset.py --role test-only`).

Compute: 1 CPU / 3 GB RAM is enough for tests and inference on small AOIs (≤ ~25 M pixels cap); training the recommended config wants a GPU (CPU training with `model_cpu.yaml` is a slow smoke-test-grade run). Expect a few hundred MB per observation GeoTIFF at the demo AOI size.

## Method, model, training, evaluation
[docs/methodology.md](docs/methodology.md) · [docs/stac_assumptions.md](docs/stac_assumptions.md) · [docs/model_card.md](docs/model_card.md) · [docs/validation.md](docs/validation.md) · [docs/research_report.md](docs/research_report.md).
**Evaluation results: none yet** - no real evaluation has been run, so no metrics are reported here. When they exist they must be reported per tier (A weak-label agreement, B spatially held-out weak-label agreement, C limited independent reference comparison); none of them is independent validation of deforestation detection.

## Screenshots
None are included because the app has not been run on real results. Capture them after a real run (checklist in `docs/publication/`).

## Configuration
`config/default.yaml` (AOI, periods, thresholds), `config/model.yaml` (recommended training), `config/model_cpu.yaml` (smoke test). The demo AOI (Kudremukh region, Western Ghats) was **not** chosen because loss is known there; coordinates are approximate.

## Known limitations
See [docs/limitations.md](docs/limitations.md). Key: tree-cover ≠ forest, weak labels, label/imagery date compatibility, annual (ambiguous-year) Hansen reference, seasonal/phenology and cloud false positives, no calibrated confidence, change detection unvalidated until compared with reference data.

## Privacy and security
No personal data; no secrets needed. Uploaded AOI GeoJSON is parsed, never executed. Do not commit `.env`, tokens or datasets.

## Deployment
[docs/deployment.md](docs/deployment.md): the public Streamlit app is a read-only viewer of precomputed outputs; heavy processing stays local. Not deployed.

## Future work
Independent validation sites, Sentinel-1 radar for cloud-robust monitoring, probability calibration, Dynamic World as additional context, time-series (≥3 dates) models, siamese change networks.

## License, citation, acknowledgments
Code: MIT (`LICENSE`; put your name). Data keep their own licences. Cite via `CITATION.cff`. Acknowledgments: ESA/Copernicus, Microsoft Planetary Computer, Element84, ESA WorldCover team, Hansen/UMD/GLAD.

## Author contributions
<Fill in truthfully: what you designed, implemented, ran and verified yourself.>
