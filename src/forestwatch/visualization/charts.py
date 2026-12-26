"""Plotly charts built strictly from run outputs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go


def forest_area_timeseries(summary: dict[str, Any]) -> go.Figure | None:
    obs = [o for o in summary.get("observations", []) if o.get("usable")]
    if len(obs) < 2:
        return None
    df = pd.DataFrame(obs)
    fig = go.Figure(go.Scatter(x=df["date"], y=df["forest_area_ha"], mode="lines+markers",
                               name="Model forest area (valid pixels only)"))
    fig.update_layout(title="Predicted forest area per usable observation",
                      yaxis_title="hectares (valid, unmasked pixels)", xaxis_title="acquisition date",
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def candidate_size_histogram(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty:
        return None
    fig = go.Figure(go.Histogram(x=df["area_ha"], nbinsx=20))
    fig.update_layout(title="Candidate polygon sizes", xaxis_title="area (ha)", yaxis_title="count",
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def candidate_scatter(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty:
        return None
    fig = go.Figure(go.Scatter(x=df["centroid_lon"], y=df["centroid_lat"], mode="markers",
                               marker=dict(size=(df["area_ha"] ** 0.5 * 4).clip(6, 40)),
                               text=df["area_ha"].round(2).astype(str) + " ha"))
    fig.update_layout(title="Spatial distribution of candidates (marker size ~ area)",
                      xaxis_title="longitude", yaxis_title="latitude", margin=dict(l=10, r=10, t=40, b=10))
    return fig
