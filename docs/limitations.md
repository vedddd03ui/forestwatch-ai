# Limitations
## Status
* Model implemented but **UNTRAINED**; no checkpoint ships. Satellite integration implemented, **live access unverified**. Offline tests executed; **the real-data pipeline has not been run**. **Independent scientific validation has not been completed.** Public deployment not completed.
## Scientific
* Candidates are **potential** tree-cover loss. False positives: clouds/shadows, phenology (deciduous leaf-off), harvest/rotation, fire, water, crops, sensor/illumination differences, model error. False negatives: partial canopy loss, clearings below the minimum area, cloud-covered loss.
* **Label/imagery dates**: WorldCover 2021 labels are only used with 2021 imagery (policy enforced; exceptions need an explicit flag). Applying a model trained on 2021 labels to 2023 imagery is a domain shift; the 2021 labels say nothing about 2023.
* WorldCover labels: tree cover ≠ forest, weak, spatially autocorrelated.
* **Hansen reference is annual** and 30 m: it cannot say whether loss in the same year as an acquisition happened before or after it. Only full calendar years between the acquisitions count; ambiguous-year pixels are excluded; strict evaluation may be unavailable for short intervals. Its loss definition differs (stand-replacement disturbance incl. harvest and fire); `treecover2000` is not applied.
* No calibrated confidence; `model_agreement_score` is heuristic.
* A geographic split inside one AOI with weak labels is **not** independent validation; see the evaluation tiers in `docs/validation.md`.
* Reflectance offset handling relies on STAC metadata or the processing baseline; if a catalogue silently serves harmonised values the heuristic sanity check may be the only safeguard.
## Technical
* Whole-AOI arrays live in RAM (cap `max_pixels` 25 M). Monsoon cloud limits usable dates; dry-season scenes are used.
* Streamlit Community Cloud cannot run the full pipeline (see `docs/deployment.md`).
* Windows: wheels exist for all dependencies (checked on PyPI) but the project has not been executed on Windows.
