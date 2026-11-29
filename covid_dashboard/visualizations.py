"""
visualizations.py
=================
Plotly figure builders.  Every function takes already-aggregated DataFrames and returns
a `plotly.graph_objects.Figure`; none of them import Streamlit.

Maps use plotly's *built-in* world geometry (matched on ISO-3 codes or country names),
so no GeoJSON file is needed.  For sub-national maps pass your own `geojson`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_processing import compact_number

SEX_COLORS = {"Male": "#4C78A8", "Female": "#E45756", "All": "#7F7F7F", "Other/Unknown": "#B9A13A"}
PRIMARY = "#D1495B"


def _tidy(fig: go.Figure, height: Optional[int] = None) -> go.Figure:
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    if height:
        fig.update_layout(height=height)
    return fig


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
def choropleth_map(
    data: pd.DataFrame,
    value_col: str,
    label: str,
    *,
    use_iso3: bool = True,
    geojson: Optional[dict] = None,
    featureidkey: Optional[str] = None,
    animation_col: Optional[str] = None,
    log_scale: bool = False,
    hover_cols: Optional[dict] = None,
    height: int = 560,
) -> go.Figure:
    """
    Choropleth of `value_col` by region.

    data         one row per region (and per frame when `animation_col` is given);
                 needs columns `region`, `iso3` (if use_iso3) and `value_col`
    use_iso3     match on the ISO-3 `iso3` column (preferred) – else on country names
    geojson      optional custom polygons; regions are matched through `featureidkey`
                 (e.g. "properties.name") against the `region` column
    log_scale    colour by log10(1+value) – keeps big countries from washing out the rest
    hover_cols   {column: d3-format} of extra fields for the tooltip
    """
    plot = data.copy()
    color_col = value_col
    vmax_raw = float(np.nanmax(plot[value_col])) if len(plot) and plot[value_col].notna().any() else 0.0
    if log_scale:
        plot["_color"] = np.log10(1 + plot[value_col].clip(lower=0))
        color_col = "_color"
    vmax = float(np.nanmax(plot[color_col])) if plot[color_col].notna().any() else 1.0
    range_color = (0, vmax if vmax > 0 else 1)

    hover = {value_col: ":,.1f"}
    if color_col != value_col:
        hover[color_col] = False
    if use_iso3 and geojson is None and "iso3" in plot:
        hover["iso3"] = False
    for col, fmt in (hover_cols or {}).items():
        if col in plot:
            hover[col] = fmt

    kwargs = dict(
        color=color_col, hover_name="region", hover_data=hover, labels={value_col: label},
        color_continuous_scale="YlOrRd", range_color=range_color,
    )
    if animation_col:
        kwargs["animation_frame"] = animation_col

    if geojson is not None:
        fig = px.choropleth(plot, geojson=geojson, locations="region", featureidkey=featureidkey, **kwargs)
        fig.update_geos(fitbounds="locations", visible=False)
    elif use_iso3:
        fig = px.choropleth(plot, locations="iso3", projection="natural earth", **kwargs)
    else:
        fig = px.choropleth(
            plot, locations="region", locationmode="country names", projection="natural earth", **kwargs
        )

    colorbar = dict(title=label, thickness=14, len=0.7)
    if log_scale and vmax_raw >= 10:
        # label the colour bar in real units (10, 100, 1K, ...) although colours use log10(1+x)
        powers = range(1, int(np.floor(np.log10(vmax_raw))) + 1)
        colorbar.update(
            tickvals=[0] + [float(np.log10(1 + 10**k)) for k in powers],
            ticktext=["0"] + [compact_number(10**k) for k in powers],
        )
    fig.update_coloraxes(colorbar=colorbar)
    return _tidy(fig, height)


# --------------------------------------------------------------------------- #
# Demographics
# --------------------------------------------------------------------------- #
def age_bar(df: pd.DataFrame, y_col: str, label: str) -> go.Figure:
    """Bars by age group (rows must already be in age order)."""
    fig = px.bar(
        df, x="age_group", y=y_col, labels={"age_group": "Age group", y_col: label},
        category_orders={"age_group": list(df["age_group"])}, color_discrete_sequence=[PRIMARY],
    )
    fig.update_traces(hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>")
    return _tidy(fig, 380)


def sex_donut(df: pd.DataFrame, value_col: str, label: str) -> go.Figure:
    """Share of the total by sex."""
    fig = px.pie(df, names="sex", values=value_col, hole=0.5, color="sex", color_discrete_map=SEX_COLORS)
    fig.update_traces(textinfo="percent+label", hovertemplate="%{label}<br>%{value:,.0f}<extra></extra>")
    fig.update_layout(showlegend=False, title_text=f"{label} – share by sex", title_x=0.5)
    return _tidy(fig, 380)


def age_sex_bars(df: pd.DataFrame, y_col: str, label: str) -> go.Figure:
    """Grouped bars: age group x sex."""
    fig = px.bar(
        df, x="age_group", y=y_col, color="sex", barmode="group", color_discrete_map=SEX_COLORS,
        labels={"age_group": "Age group", y_col: label},
        category_orders={"age_group": list(dict.fromkeys(df["age_group"]))},
    )
    return _tidy(fig, 380)


def population_pyramid(df: pd.DataFrame, y_col: str, label: str) -> go.Figure:
    """Back-to-back horizontal bars (males left, females right) by age group."""
    d = df[df["sex"].isin(["Male", "Female"])].copy()
    d["signed"] = np.where(d["sex"] == "Male", -d[y_col], d[y_col])
    fig = px.bar(
        d, y="age_group", x="signed", color="sex", orientation="h", barmode="relative",
        color_discrete_map=SEX_COLORS, custom_data=[y_col],
        category_orders={"age_group": list(dict.fromkeys(d["age_group"]))},
        labels={"age_group": "Age group", "signed": label},
    )
    peak = float(d[y_col].max()) if len(d) and d[y_col].max() > 0 else 1.0
    magnitude = 10 ** np.floor(np.log10(peak))
    nice_peak = float(np.ceil(peak / magnitude) * magnitude)  # round the axis end up, e.g. 72.9M -> 80M
    ticks = np.linspace(-nice_peak, nice_peak, 5)
    fig.update_xaxes(
        tickvals=ticks, ticktext=[compact_number(abs(t)) for t in ticks], title=label,
        range=[-nice_peak * 1.02, nice_peak * 1.02],
    )
    # categoryarray runs bottom -> top on a vertical axis, so youngest ends up at the bottom
    fig.update_yaxes(categoryorder="array", categoryarray=list(dict.fromkeys(d["age_group"])))
    fig.update_traces(hovertemplate="%{y} (%{fullData.name})<br>%{customdata[0]:,.1f}<extra></extra>")
    return _tidy(fig, 380)


def cfr_bar(df: pd.DataFrame) -> go.Figure:
    """Deaths as a percentage of cases, by age group."""
    fig = px.bar(
        df, x="age_group", y="cfr_pct", labels={"age_group": "Age group", "cfr_pct": "Deaths / cases (%)"},
        category_orders={"age_group": list(df["age_group"])}, color_discrete_sequence=["#5B5F97"],
        text=df["cfr_pct"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}%"),
    )
    fig.update_traces(textposition="outside", hovertemplate="%{x}<br>%{y:.3f}%<extra></extra>")
    return _tidy(fig, 380)


def top_regions_bar(df: pd.DataFrame, y_col: str, label: str, n: int = 10) -> go.Figure:
    """Horizontal bars for the `n` regions with the highest `y_col`."""
    top = df.sort_values(y_col, ascending=False).head(n)
    fig = px.bar(
        top, y="region", x=y_col, orientation="h", labels={"region": "", y_col: label},
        color_discrete_sequence=[PRIMARY],
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(hovertemplate="%{y}<br>%{x:,.1f}<extra></extra>")
    return _tidy(fig, max(260, 30 * len(top) + 80))


# --------------------------------------------------------------------------- #
# Trends
# --------------------------------------------------------------------------- #
def trend_lines(
    wide: pd.DataFrame, y_label: str, *, raw: Optional[pd.DataFrame] = None, height: int = 460
) -> go.Figure:
    """
    Line chart of a wide table (index = date, one column per series).
    With a single series and a different `raw` table, the unsmoothed values are drawn faintly.
    """
    fig = go.Figure()
    if raw is not None and wide.shape[1] == 1 and not raw.equals(wide):
        col = raw.columns[0]
        fig.add_trace(
            go.Scatter(x=raw.index, y=raw[col], mode="lines", name="Unsmoothed",
                       line=dict(width=1, color="rgba(120,120,120,0.45)"), hovertemplate="%{y:,.1f}")
        )
    for col in wide.columns:
        fig.add_trace(
            go.Scatter(x=wide.index, y=wide[col], mode="lines", name=str(col),
                       line=dict(width=2.5 if wide.shape[1] == 1 else 2), hovertemplate="%{y:,.1f}")
        )
    fig.update_layout(
        hovermode="x unified", yaxis_title=y_label, xaxis_title=None,
        legend=dict(orientation="h", yanchor="top", y=-0.12), height=height,
    )
    return _tidy(fig)
