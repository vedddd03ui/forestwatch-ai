# Deployment
**Not deployed (v0.2).** No public URL exists. Streamlit requirement is `streamlit>=1.35,<2` (tested with 1.67.0).

## Platform facts (Streamlit Community Cloud docs, checked via web search; limits can change without notice)
Approx. limits quoted in docs (as of Feb 2024): CPU up to 2 cores, memory ~690 MB–2.7 GB, storage up to 50 GB; apps sleep after 12 h without traffic; dependencies come from `requirements.txt` (pin Streamlit). Consequently: **no satellite download, no training, no torch** on the public app.

## Recommended setup: read-only viewer
1. Run the pipeline locally; copy a small, genuine `outputs/<run>/` (GeoJSON, CSV, PNGs, GeoTIFFs, `run_summary.json`) and `models/<run>/best.pt.json` (metadata only) into the repo — *remove the lines in `.gitignore` for those files only if licences allow* (derived Sentinel-2/WorldCover products are CC-BY/Copernicus-open; keep attribution). Keep files small.
2. Push to GitHub; at share.streamlit.io choose repo, branch, `app.py`. Dependencies: root `requirements.txt` (viewer only).
3. Secrets: none needed. If ever required use the app's Secrets settings, never the repo.
4. The "New analysis" tab only builds a config/commands; processing stays local. The app states when no run exists.

## Docker (local/server)
`docker compose up --build` serves on :8501 with data/models/outputs volumes.

## Troubleshooting
"Oh no." → memory limit (reduce raster previews); import errors → check `requirements.txt` pins; empty app → no `outputs/*/run_summary.json`; `rasterio` wheel errors → use Python 3.10–3.13 wheels; network errors in `check_data_access.py` → firewall/proxy, try the fallback catalogue; `x-deny-reason` proxy headers → allow the listed hosts.
A deployment that only shows the viewer must not be described as running the full workflow.
