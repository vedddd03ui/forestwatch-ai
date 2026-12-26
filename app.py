"""ForestWatch AI - Streamlit viewer/controller. Shows only outputs produced by the real pipeline."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st
import yaml

from forestwatch.errors import GeometryError
from forestwatch.geospatial.geometry import (
    bbox_to_polygon,
    check_aoi_size,
    parse_geojson_polygon,
)
from forestwatch.visualization import charts

st.set_page_config(page_title="ForestWatch AI", page_icon="🌲", layout="wide")
OUTPUT_DIR = Path(os.environ.get("FORESTWATCH_OUTPUT_DIR", ROOT / "outputs"))
MODEL_DIR = Path(os.environ.get("FORESTWATCH_MODEL_DIR", ROOT / "models"))

LIMITATIONS = """
* Output is **potential forest cover loss** (candidate), not confirmed deforestation.
* Causes of false positives: residual clouds/shadows, seasonal leaf shedding, harvest/rotation, fire, flooding,
  sensor/illumination differences and plain classification error.
* Training labels (ESA WorldCover tree cover) are **weak labels** and a tree-cover class is not a forest definition.
* `model_agreement_score` is a heuristic model-agreement value - **not** a calibrated probability of deforestation.
* Change detection performance is only validated if an evaluation file with a reference exists (see Analysis tab).
"""


@st.cache_data(show_spinner=False)
def list_runs(base: str) -> list[str]:
    return sorted(p.parent.name for p in Path(base).glob("*/run_summary.json"))


@st.cache_data(show_spinner=False)
def load_summary(run_dir: str) -> dict:
    return json.loads((Path(run_dir) / "run_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_candidates_csv(run_dir: str) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "candidates.csv")


def model_status() -> list[dict]:
    metadata_files = set(MODEL_DIR.glob("**/*.pt.json"))
    metadata_files.update(OUTPUT_DIR.glob("**/*.pt.json"))

    return [
        json.loads(p.read_text(encoding="utf-8")) | {"file": str(p)}
        for p in sorted(metadata_files)
    ]
def empty_state() -> None:
    st.info("**No analysis results found.** ForestWatch AI only displays outputs of the real pipeline; "
            "it never shows placeholder detections.")
    st.markdown("""Run (on a machine with internet access, see README):
```
python scripts/check_data_access.py
python scripts/download_data.py --config config/default.yaml --labels
python scripts/prepare_dataset.py --observations data/<aoi>/observations --labels data/<aoi>/labels/worldcover.tif --out data/<aoi>/dataset.npz
python scripts/train_model.py --dataset data/<aoi>/dataset.npz
python scripts/run_inference.py --observations data/<aoi>/observations --checkpoint models/run1/best.pt
```""")


st.title("🌲 ForestWatch AI")
st.caption("Sentinel-2 based *potential* forest cover loss detection · engineering implementation · scientifically unvalidated unless an evaluation is shown")

models = model_status()
with st.sidebar:
    st.header("Run")
    runs = list_runs(str(OUTPUT_DIR)) if OUTPUT_DIR.exists() else []
    run = st.selectbox("Analysis run", runs) if runs else None
    st.divider()
    st.subheader("Model status")
    if not models:
        st.error("MODEL UNTRAINED: no checkpoint metadata found in models/")
    for m in models:
        st.write(f"`{Path(m['file']).name}`")
        st.write(f"status: **{m.get('status')}**, data: **{m.get('data_provenance')}**, "
                 f"evaluated: **{m.get('evaluated', False)}**")

tab_over, tab_map, tab_cmp, tab_an, tab_exp, tab_new, tab_lim = st.tabs(
    ["Overview", "Map", "Date comparison", "Analysis", "Export", "New analysis", "Limitations"])

if run is None:
    for t in (tab_over, tab_map, tab_cmp, tab_an, tab_exp):
        with t:
            empty_state()
    summary, run_dir = None, None
else:
    run_dir = OUTPUT_DIR / run
    summary = load_summary(str(run_dir))

if summary:
    res, mdl = summary["result"], summary["model"]
    for w in summary.get("warnings", []):
        (st.error if ("NOT REAL" in w or "NOT A GENUINELY" in w) else st.warning)(w)
    with tab_over:
        st.subheader(f"{summary['aoi_name']} · {res['earlier_date']} → {res['later_date']}")
        c = st.columns(4)
        c[0].metric("Usable observations", f"{res['n_usable_observations']} / {res['n_observations_total']}")
        c[1].metric("Earlier forest area (model)", f"{res['earlier_forest_area_ha']:.1f} ha")
        c[2].metric("Candidate loss area", f"{res['candidate_area_ha']:.2f} ha", f"{res['candidate_area_km2']:.4f} km²", delta_color="off")
        c[3].metric("Candidate polygons", res["n_candidates"])
        st.write(f"**Data quality:** {summary['quality_status']} · **Method:** {res['method']}")
        st.write(f"**Model:** `{mdl['version']}` · status `{mdl['status']}` · trained on `{mdl['data_provenance']}` data · "
                 f"independently evaluated: `{mdl['evaluated']}`")
        if res.get("empty_result_note"):
            st.success(res["empty_result_note"])
        st.dataframe(pd.DataFrame(summary["observations"])[["date", "scene_id", "catalog", "scene_cloud_cover_pct",
                                                           "valid_fraction", "usable", "data_provenance"]], hide_index=True)
    with tab_map:
        from streamlit_folium import st_folium

        from forestwatch.visualization.maps import build_map
        dates = [o["date"] for o in summary["observations"] if o["usable"]]
        d = st.selectbox("Observation layer", dates, index=len(dates) - 1, key="map_date")
        st_folium(build_map(run_dir, summary, d), height=600, use_container_width=True, returned_objects=[])
        st.caption("Basemaps are OpenStreetMap / Esri imagery (NOT Sentinel-2). The 'Sentinel-2 L2A true colour' layer is the processed preview of the selected acquisition.")
        cdf = load_candidates_csv(str(run_dir))
        if len(cdf):
            pick = st.selectbox("Inspect candidate", cdf["candidate_id"])
            st.json(cdf[cdf["candidate_id"] == pick].iloc[0].dropna().to_dict())
    with tab_cmp:
        from streamlit_folium import st_folium

        from forestwatch.visualization.maps import build_map
        dates = [o["date"] for o in summary["observations"] if o["usable"]]
        a, b = st.columns(2)
        da = a.selectbox("Earlier observation", dates, index=0)
        db = b.selectbox("Later observation", dates, index=len(dates) - 1)
        if da == db:
            st.warning("Select two different dates.")
        for col, dd in ((a, da), (b, db)):
            with col:
                st.markdown(f"**Acquired {dd}**")
                st_folium(build_map(run_dir, summary, dd, show_candidates=False), height=450, key=f"cmp_{dd}_{col}",
                          use_container_width=True, returned_objects=[])
        excluded = [o for o in summary["observations"] if not o["usable"]]
        for o in excluded:
            st.warning(f"{o['date']} excluded: {o.get('exclusion_reason')}")
   
    with tab_an:
        cdf = load_candidates_csv(str(run_dir))

        fig = charts.forest_area_timeseries(summary)
        if fig:
            st.plotly_chart(fig)
        else:
            st.info("Time series needs >= 2 usable observations.")

        if len(cdf):
            for f in (
                charts.candidate_size_histogram(cdf),
                charts.candidate_scatter(cdf),
            ):
                st.plotly_chart(f)
        else:
            st.success(
                "No candidate polygons: no qualifying change was detected "
                "in this area and period."
            )

        st.caption(summary["score_note"])

        # Held-out test evaluation
        evals = sorted(OUTPUT_DIR.rglob("segmentation_test.json"))

        if evals:
            for f in evals:
                report = json.loads(f.read_text(encoding="utf-8"))
                positive = report.get("positive_class", {})

                st.markdown("#### Held-out test evaluation")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Precision", f"{positive['precision']:.2%}")
                c2.metric("Recall", f"{positive['recall']:.2%}")
                c3.metric("F1 score", f"{positive['f1']:.2%}")
                c4.metric("IoU", f"{positive['iou']:.2%}")

                st.caption(
                    f"Evaluation report: {f.relative_to(OUTPUT_DIR)}"
                )

                st.info(
                    "Evaluation tier B: spatial holdout, weak-label agreement. "
                    "These metrics measure agreement with ESA WorldCover-derived "
                    "labels, not independent real-world forest validation."
                )
        else:
            st.warning(
                "No held-out evaluation report found. "
                "Model performance has not been evaluated."
            )

    with tab_exp:
        for name, mime in (
            ("candidates.geojson", "application/geo+json"),
            ("candidates.csv", "text/csv"),
            ("candidate_loss.tif", "image/tiff"),
            ("run_summary.json", "application/json"),
        ):
            p = run_dir / name
            if p.exists():
                st.download_button(
                    f"Download {name}",
                    p.read_bytes(),
                    file_name=f"{run}_{name}",
                    mime=mime,
                )


with tab_new:
    st.write("Define an AOI and settings, validate it, and get a config + exact commands. "
             "(Processing runs through the CLI because satellite download/training exceed typical hosting limits.)")
    mode = st.radio("AOI input", ["Bounding box", "Upload GeoJSON polygon"], horizontal=True)
    bbox = None
    try:
        if mode == "Bounding box":
            c = st.columns(4)
            w, s, e, n = (c[0].number_input("West", value=75.20, format="%.5f"), c[1].number_input("South", value=13.15, format="%.5f"),
                          c[2].number_input("East", value=75.28, format="%.5f"), c[3].number_input("North", value=13.23, format="%.5f"))
            geom = bbox_to_polygon((w, s, e, n))
        else:
            up = st.file_uploader("GeoJSON (one polygon, EPSG:4326)", type=["geojson", "json"])
            geom = parse_geojson_polygon(json.loads(up.getvalue())) if up else None
        if geom is not None:
            area = check_aoi_size(geom)
            st.success(f"Valid AOI · {area:.1f} km²")
            bbox = [round(v, 5) for v in geom.bounds]
    except (GeometryError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Invalid AOI: {exc}")
    if bbox:
        from streamlit_folium import st_folium

        from forestwatch.visualization.maps import aoi_preview_map
        st_folium(aoi_preview_map(tuple(bbox)), height=300, use_container_width=True, returned_objects=[])
        c1, c2, c3 = st.columns(3)
        d1, d2 = c1.text_input("Baseline start/end", "2021-01-01/2021-03-31"), c2.text_input("Monitoring start/end", "2023-01-01/2023-03-31")
        cloud = c3.slider("Max scene cloud cover (%)", 0, 100, 30)
        min_ha = st.number_input("Minimum candidate area (ha)", 0.0, 100.0, 0.5)
        try:
            (b0, b1), (m0, m1) = d1.split("/"), d2.split("/")
            cfgd = {"aoi": {"name": "custom_aoi", "bbox": bbox},
                    "search": {"max_cloud_cover": cloud, "periods": [{"name": "baseline", "start": b0, "end": b1},
                                                                       {"name": "monitoring", "start": m0, "end": m1}]},
                    "change": {"min_area_ha": min_ha}}
            from forestwatch.config import config_from_dict
            config_from_dict(cfgd)  # validate
            text = yaml.safe_dump(cfgd, sort_keys=False)
            st.code(text, language="yaml")
            st.download_button("Download config", text, "custom_config.yaml")
            st.code("python scripts/check_data_access.py --config custom_config.yaml\n"
                    "python scripts/download_data.py --config custom_config.yaml\n"
                    "python scripts/run_inference.py --config custom_config.yaml --observations data/custom_aoi/observations --checkpoint models/<run>/best.pt")
        except Exception as exc:
            st.error(f"Config invalid: {exc}")

with tab_lim:
    st.markdown(LIMITATIONS)
    st.write("See `docs/limitations.md` and `docs/model_card.md`.")
