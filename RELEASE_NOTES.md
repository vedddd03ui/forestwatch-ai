# ForestWatch AI v0.2.0 - release notes (corrected release after independent audit)

**Not published or pushed anywhere.** Local git: baseline tag `v0.1.0`, work on branch `release/v0.2`.
Note on provenance: the original v0.1 git history was lost in a sandbox reset; the `v0.1.0` tag was recreated from the delivered `forestwatch-ai.zip` (commit message says so). The old ZIP is untouched.

## Status
Model implemented, **untrained**. Satellite integration implemented, **live access unverified**. Real-data pipeline **not run**. Independent validation **not done**. Deployment **not done**. 99 offline tests pass (Affine 3.0.1 and 2.4.0); 2 network tests fail without DNS when run explicitly.

## Changes
1. **Temporal compatibility (scientific fix).** `prepare_dataset` now enforces a policy: scenes outside the WorldCover label year (+/- `reference.label_period_tolerance_days`, default 0) are **excluded** and recorded; `reference.allow_temporal_mismatch: true` is required to override (flagged in dataset metadata, checkpoints and run summaries). Imagery dates, label period and the basis of the label year are stored in dataset metadata; a label-year mismatch between file tag and config is an error. Previously mismatches only produced a warning.
2. **Hansen evaluation (scientific fix).** New `forestwatch/data/reference.py`: annual `lossyear` is used only for calendar years lying entirely between the acquisitions; years containing an acquisition are excluded from evaluation; if none is eligible the result is `unavailable` (exit code 3). `config.reference.hansen_loss_years` and `evaluate_model.py --loss-years` were **removed** (the interval is now derived from the run's dates; `--run-summary` added).
3. **Evaluation tiers** A (weak-label agreement), B (spatially held-out weak-label agreement), C (limited independent reference comparison) recorded in each evaluation JSON; docs no longer imply independent validation.
4. **Affine test failures fixed.** Cause: the tests used `TRANSFORM @ TRANSFORM.translation(...)`, unsupported by Affine 2.4.0 (and with different semantics than intended: it shifted by a pixel, not map units). Production code never composes transforms (attribute access only). Fixtures now use an explicit `shift_transform`; new tests check shifted-grid polygon bounds, GeoJSON lon/lat against pyproj, resolution-dependent areas, hole/diagonal topology. CI runs both Affine 2.4.0 and >=3.
5. **Reflectance handling.** `convert_dn` (catalogue flag > STAC `raster:bands` scale/offset > processing baseline), **refuses** when undeterminable instead of defaulting to "no offset"; method stored per observation; heuristic sanity warnings. `SceneRecord.scale_offset` added. `check_data_access.py` now reports the offset basis and asset keys of live items.
6. **Parity test**: training dataset features are bit-identical (up to float16 storage) to the features the pipeline feeds the model.
7. **Windows/portability**: UTF-8 explicit I/O everywhere, `.gitattributes`, `docs/windows_setup.md` (PowerShell), Windows CI job configured (not yet run), Streamlit lower bound relaxed to 1.35 and the version-fragile `width` argument removed.
8. Docs updated: README, methodology, data_sources, new `stac_assumptions.md`, model card, validation, limitations, research report, deployment, publication materials.

## Behaviour changes to be aware of
* The default 2023 scene no longer enters training datasets (it is still used for inference).
* Old configs containing `reference.hansen_loss_years` now fail validation (unknown key).
* Items without determinable reflectance offset now raise instead of silently using DN/10000.

## Known remaining work
Verify live catalogue access; run download, training and evaluation; collect independent reference samples; execute on Windows; deploy a read-only viewer; re-verify citations.
