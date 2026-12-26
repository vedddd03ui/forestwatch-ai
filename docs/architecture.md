# Architecture
```mermaid
flowchart TD
  subgraph Data
    CAT[catalog.py STAC search/parse] --> DL[download.py windowed read to UTM grid] --> OBS[(obs_*.tif 6 bands + SCL)]
    DL --> LAB[(WorldCover / Hansen rasters)]
  end
  OBS --> PRE[preprocessing.py valid mask + features]
  PRE --> PREP[prepare.py + dataset.py block split] --> TRAIN[train.py] --> CKPT[(best.pt + .json)]
  CKPT --> INF[inference.py strict load, tiled predict]
  PRE --> PIPE[pipeline.py]
  INF --> PIPE --> CMP[compare.py] --> FIL[filtering.py MMU] --> POL[polygons.py] --> EXP[export.py]
  EXP --> OUT[(outputs/<run>/)] --> APP[app.py Streamlit + maps.py + charts.py]
```
Layering: `forestwatch.*` is importable without Streamlit; the app only reads `outputs/<run>/run_summary.json`, `candidates.*`, rasters/PNGs. The app and `forestwatch.config/geospatial/visualization` never import torch, so the viewer deploys without it. Scripts are thin CLIs over package functions.

Run directory contents: `run_summary.json`, `candidates.geojson|csv`, `candidate_loss.tif`, `forest_<date>.tif|png`, `preview_<date>.png`.
