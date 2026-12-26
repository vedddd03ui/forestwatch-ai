# STAC integration: what is known vs assumed
Live catalogue access has **never** been verified from the development sandbox (DNS blocked, re-checked in v0.2). The table separates facts found in public documentation during development from recollection. Run `python scripts/check_data_access.py` on a networked machine to turn assumptions into evidence (it now also prints each item's processing baseline, offset flag, `raster:bands` scale/offset and asset keys).

| Item | Basis | Status |
|---|---|---|
| Earth Search endpoint `https://earth-search.aws.element84.com/v1`, collection `sentinel-2-l2a` | third-party documentation examples (stackstac docs, sits book) | documented elsewhere, **not live-verified** |
| Earth Search asset keys `blue, green, red, nir, nir08, swir16, swir22, scl` (+ `*-jp2` variants) | item listing in stackstac documentation (2020 scenes) | documented elsewhere, **not live-verified for 2021/2023 scenes** |
| Planetary Computer endpoint `https://planetarycomputer.microsoft.com/api/stac/v1`, collection `sentinel-2-l2a`, asset keys `B02…B12, SCL`, property `s2:processing_baseline`, anonymous SAS signing via `planetary_computer.sign` | author recollection of PC documentation | **unverified assumption** |
| WorldCover collection `esa-worldcover`, asset `map` on PC | author recollection | **unverified assumption** |
| Hansen tile URL `https://storage.googleapis.com/earthenginepartners-hansen/<GFC-YYYY-vX.Y>/Hansen_<GFC-YYYY-vX.Y>_lossyear_<lat>_<lon>.tif`; versions up to at least GFC-2024-v1.12 exist | Earth Engine catalogue/GFW documentation and an R helper using the same pattern | documented elsewhere, **not live-verified** |
| Copernicus Data Space STAC `https://stac.dataspace.copernicus.eu/v1` | forum post showing items declaring scale 0.0001 / offset -0.1 | diagnostics only; asset access needs credentials |
| Sentinel-2 L2A offset: BOA_ADD_OFFSET = -1000 DN for **processing baseline ≥ 04.00**, none before; reflectance = (DN+offset)/10000; offset must follow the product's baseline, not the acquisition date (some older scenes were reprocessed) | ESA/community documentation, Google Earth Engine harmonised-collection notes, STEP forum | documented fact |
| Whether Earth Search serves harmonised (offset already removed) values and flags it with `earthsearch:boa_offset_applied` | could not be confirmed | **unverified** |
| SCL classes (0 nodata, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow) and 20 m native SCL/B11/B12 | Sen2Cor/ESA documentation | documented fact |

## How the code avoids guessing (v0.2)
`convert_dn` decides the reflectance conversion in this order: (1) catalogue flag says offset already applied → `DN × 1e-4`; (2) STAC `raster:bands` scale/offset on the asset → `DN × scale + offset`; (3) processing baseline ≥ 04.00 → `(DN − 1000)/10000`, else `DN/10000`; otherwise it **raises** (no silent default). Method strings are stored in each observation GeoTIFF (`reflectance_method` tag). `reflectance_sanity` adds heuristic warnings (blue band mostly 0 → offset possibly applied twice; darkest 1% > 0.08 → offset possibly not removed) that surface in `run_summary.json`.

**Remaining risk:** if a catalogue serves already-harmonised values without flagging it and without a contradicting `raster:bands` entry, the baseline branch would subtract twice. The sanity heuristic is designed to catch this, but it is a heuristic. Inspect the diagnostic output before trusting a first run.

Other design points: bands are read with GDAL range requests through `rasterio.warp.reproject` onto one UTM grid (bilinear for reflectance bands, nearest for SCL); B11/B12/SCL (20 m native) are resampled to 10 m; nodata DN 0 becomes NaN; the fallback catalogue is used only when the primary raises a data-access error or finds nothing, and the catalogue actually used is recorded per scene.
