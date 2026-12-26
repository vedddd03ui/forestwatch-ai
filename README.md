#  ForestWatch AI

**Satellite-based forest-cover monitoring and potential forest-loss screening using Sentinel-2 imagery and deep learning.**

ForestWatch AI is an end-to-end geospatial machine learning project that uses Sentinel-2 multispectral imagery and a PyTorch U-Net model to estimate tree cover across multiple observation dates. It compares predicted tree-cover masks and identifies areas of potential forest-cover loss for further investigation.

> **Project status:** Portfolio-ready research prototype. A local model has been trained and evaluated against ESA WorldCover-derived weak labels. Potential loss detections are screening candidates, not confirmed deforestation. Independent scientific validation has not been completed.

## Project overview

ForestWatch AI combines:

- Sentinel-2 Level-2A satellite imagery.
- Multispectral feature engineering.
- A U-Net semantic segmentation model implemented in PyTorch.
- ESA WorldCover tree-cover labels for weakly supervised training.
- Spatially separated training, validation and test patches.
- Two-date tree-cover comparison.
- Geospatial candidate-loss exports.
- A Streamlit dashboard for exploring analysis outputs.

The pilot experiment uses a custom area of interest near **Mahad, Raigad district, Maharashtra, India**.

## Pilot experiment

| Parameter | Value |
|---|---|
| Study area | Mahad, Raigad, Maharashtra |
| Approximate AOI area | 23.5 km² |
| Satellite | Sentinel-2 L2A |
| Baseline observation | 13 February 2021 |
| Monitoring observation | 3 February 2023 |
| Cloud cover, baseline | ~2.45% |
| Cloud cover, monitoring | ~0.003% |
| Spatial resolution | 10 m |
| Model | U-Net |
| Framework | PyTorch |
| Compute | NVIDIA GTX 1050 GPU |

Two real Sentinel-2 observations were successfully retrieved and processed through the local pipeline.

## Model training and evaluation

The U-Net model was trained using ESA WorldCover 2021 tree-cover labels. The dataset uses spatially separated patches to reduce direct spatial overlap between training, validation and test samples.

Training stopped after 9 epochs through early stopping.

### Held-out test results

| Metric | Result |
|---|---:|
| Precision | 0.8034 |
| Recall | 0.7262 |
| F1-score | 0.7747 |
| Intersection over Union (IoU) | 0.6324 |
| Test patches | 15 |

Best validation IoU: **0.4542**

**Important interpretation:** These segmentation metrics measure agreement with WorldCover-derived weak labels. They do not measure independently verified forest-cover accuracy or deforestation-detection accuracy. The evaluation is limited by the small pilot dataset and the use of weak labels.

## Change-detection outputs

The inference pipeline produces:

- Predicted tree-cover masks for each observation.
- A potential-loss raster.
- Candidate regions in CSV format.
- Georeferenced raster and vector outputs.
- PNG previews and a run summary.

The Mahad pilot dashboard reported a preliminary candidate-loss area of **330.97 hectares**.

This is a model-derived screening estimate, not a measurement of confirmed deforestation. It may include classification errors, seasonal changes, shadows, harvesting, fire or other land-cover changes. It requires independent verification before being interpreted as actual forest loss.

## Application

The Streamlit interface provides:

- Overview of an analysis run.
- Map-based exploration.
- Date comparison.
- Model analysis and evaluation information.
- Export options.
- New analysis configuration.
- Scientific limitations and interpretation guidance.

Run the application locally:

```powershell
streamlit run app.py
```

Then open `http://localhost:8501`.

## Installation

### Requirements

- Python 3.12
- Git
- Windows, Linux or macOS
- NVIDIA GPU recommended for model training and inference; CPU execution may be slower.

### Setup

```bash
git clone https://github.com/vedddd03ui/forestwatch-ai.git
cd forestwatch-ai
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements-full.txt
pip install -e . --no-deps
```

For local source imports in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

## Reproducing the pilot workflow

The following commands describe the local Mahad experiment workflow. The configuration and satellite data used in the experiment are local