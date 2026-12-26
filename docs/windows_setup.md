# Windows setup (PowerShell, Python 3.12)

**Status:** written from source inspection and PyPI wheel checks. **Not executed on Windows** by the author. A `windows-latest` CI job is configured (`.github/workflows/tests.yml`) but has not run yet.

Evidence gathered (Linux sandbox, `pip download --platform win_amd64 --python-version 3.12 --only-binary=:all:`): binary wheels exist on PyPI for numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, pyyaml, **rasterio 1.5.2**, **shapely 2.2.0**, **pyproj 3.8.0**, pillow, torch 2.15.0 (127 MB, looks CPU-only), and pure-python wheels for affine 3.0.1, geopandas 1.2.0, streamlit 1.67.0, folium 0.20.0, plotly 7.1.0, pystac-client 0.9.1, planetary-computer 1.0.0. So no compiler or separate GDAL install should be needed. This proves wheel availability, not that the program runs on Windows.

```powershell
# 1. virtual environment (PowerShell)
py -3.12 -m venv .venv
# 2. activate (if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 3. dependencies  (viewer only: pip install -r requirements.txt)
pip install -r requirements-full.txt
pip install -e . --no-deps
# GPU users: install a CUDA build of torch from https://pytorch.org first, then the line above.

# 4. data access diagnostics (needs internet; writes a JSON report)
python scripts/check_data_access.py --catalog configured --report outputs/access_report.json
# 5. download imagery + labels (AOI window only)
python scripts/download_data.py --dry-run
python scripts/download_data.py --labels --hansen
# 6. prepare dataset (only temporally compatible scenes are used for training)
python scripts/prepare_dataset.py --observations data/kudremukh_demo/observations `
   --labels data/kudremukh_demo/labels/worldcover.tif --out data/kudremukh_demo/dataset.npz
# 7. train (CPU smoke config shown; use config/model.yaml on a GPU)
python scripts/train_model.py --config config/model_cpu.yaml --dataset data/kudremukh_demo/dataset.npz --out-dir models/run1
# 8. evaluate (segmentation vs held-out weak labels; then change agreement vs temporally eligible Hansen years)
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/kudremukh_demo/dataset.npz --split test
# 9. inference + candidates, then change evaluation
python scripts/run_inference.py --observations data/kudremukh_demo/observations --checkpoint models/run1/best.pt
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/kudremukh_demo/dataset.npz `
   --candidate-tif outputs/kudremukh_demo/candidate_loss.tif --hansen-tif data/kudremukh_demo/labels/hansen_lossyear.tif
# 10. dashboard
streamlit run app.py
# 11. tests
python -m pytest            # offline;   python -m pytest -m network   # live data
```
PowerShell uses the backtick `` ` `` for line continuation (not `\`).

## Windows-specific notes
* Use `python`, not `python3`. Paths in docs use `/`, which Python accepts on Windows.
* Files are read/written as UTF-8 explicitly, so non-ASCII AOI names are safe regardless of the console code page (tested with a non-ASCII config and a path containing spaces on Linux only).
* Long paths: if installation fails with path-length errors, enable long paths in Windows or use a short folder such as `C:\fw`.
* `rasterio` bundles GDAL in its wheel; do not mix with an OSGeo4W/conda GDAL in the same environment.
* Streamlit on first run may ask for an e-mail; `.streamlit/config.toml` already sets `headless` and disables usage stats.
* Corporate proxies: set `HTTPS_PROXY`; GDAL range requests honour it, but if `check_data_access.py` shows DNS/TLS failures ask IT to allow the catalogue and storage hosts.
* Antivirus may slow the first `import torch`.
