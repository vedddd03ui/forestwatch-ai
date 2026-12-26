"""Folium maps. Basemap tiles are labelled honestly; Sentinel-2 layers are processed previews."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium

LEGEND = """
<div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999; background: white; padding: 8px 10px;
 border: 1px solid #888; font-size: 12px; color:#222">
<b>Legend</b><br>
<span style="background:#1a9850;display:inline-block;width:12px;height:12px"></span> Predicted forest (model)<br>
<span style="background:#e31a1c;display:inline-block;width:12px;height:12px"></span> Candidate potential loss<br>
<span style="border:2px dashed #3366ff;display:inline-block;width:10px;height:10px"></span> AOI<br>
<i>Candidates are unverified.</i></div>"""


def _bounds(summary: dict[str, Any]) -> list[list[float]]:
    w, s, e, n = summary["grid"]["bounds_wgs84"]
    return [[s, w], [n, e]]


def build_map(run_dir: Path, summary: dict[str, Any], date_key: str | None = None,
              show_candidates: bool = True) -> folium.Map:
    """Map for one run: basemaps, optional Sentinel-2 true-colour preview, forest mask, candidates."""
    b = _bounds(summary)
    m = folium.Map(location=[(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2], zoom_start=13,
                   tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap basemap (not Sentinel-2)").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics", name="Esri World Imagery basemap (not Sentinel-2)",
        show=False).add_to(m)
    folium.Rectangle(bounds=b, color="#3366ff", dash_array="6", fill=False, weight=2,
                     tooltip="Area of interest").add_to(folium.FeatureGroup(name="AOI").add_to(m))
    obs = [o for o in summary.get("observations", []) if o.get("usable")]
    chosen = [o for o in obs if o["date"] == date_key] if date_key else obs[-1:]
    for o in chosen:
        for key, label, show in (("preview_png", f"Sentinel-2 L2A true colour {o['date']} (processed preview)", True),
                                 ("forest_png", f"Predicted forest {o['date']} (model)", True)):
            p = run_dir / o.get(key, "")
            if o.get(key) and p.is_file():
                folium.raster_layers.ImageOverlay(str(p), bounds=b, name=label, opacity=0.8 if key == "forest_png" else 1.0,
                                                  show=show).add_to(m)
    cand = run_dir / "candidates.geojson"
    if show_candidates and cand.is_file():
        data = json.loads(cand.read_text(encoding="utf-8"))
        if data.get("features"):
            fields = [f for f in ("candidate_id", "area_ha", "earlier_date", "later_date", "model_agreement_score",
                                  "mean_ndvi_change", "status") if f in data["features"][0]["properties"]]
            folium.GeoJson(data, name="Candidate potential forest loss", style_function=lambda _: {
                "color": "#e31a1c", "weight": 2, "fillOpacity": 0.35},
                tooltip=folium.GeoJsonTooltip(fields=fields),
                popup=folium.GeoJsonPopup(fields=fields, labels=True)).add_to(m)
    m.fit_bounds(b)
    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(LEGEND))
    return m


def aoi_preview_map(bbox: tuple[float, float, float, float]) -> folium.Map:
    w, s, e, n = bbox
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=12)
    folium.Rectangle([[s, w], [n, e]], color="#3366ff", fill=True, fill_opacity=0.1).add_to(m)
    m.fit_bounds([[s, w], [n, e]])
    return m
