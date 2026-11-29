"""
COVID-19 Spread & Demographics Explorer
=======================================
Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub and point Streamlit Community Cloud at app.py

Layout of the project
    app.py                    this file – UI only (sidebar, tabs, wiring)
    data_loader.py            CSV loading, schema mapping, cleaning
    data_processing.py        filters, aggregation, per-100k, smoothing, KPIs
    visualizations.py         Plotly figure builders
    generate_sample_data.py   builds the synthetic demographic demo dataset
    prepare_jhu_data.py       offline converter for raw Johns Hopkins files
    data/                     bundled CSVs (the app never calls an external API)
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import data_loader as dl
import data_processing as dp
import visualizations as viz

st.set_page_config(page_title="COVID-19 Explorer", page_icon="🦠", layout="wide")

SRC_UPLOAD = "Upload my own CSV"
SOURCES = list(dl.BUNDLED_DATASETS) + [SRC_UPLOAD]
SYNTHETIC_KEY = "Synthetic demographic demo"


# --------------------------------------------------------------------------- #
# Cached loaders (cleaning runs once per dataset, not on every widget click)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading and cleaning data…")
def load_bundled(key: str):
    return dl.load_bundled_dataset(key)


@st.cache_data(show_spinner="Cleaning uploaded data…")
def load_upload(file_bytes: bytes, file_name: str):
    return dl.load_uploaded_csv(file_bytes, file_name)


def show(fig, key: str) -> None:
    """Render a Plotly figure at full container width."""
    st.plotly_chart(fig, width="stretch", key=key)


def use_synthetic_demo() -> None:
    """Button callback: switch the sidebar source radio."""
    st.session_state["source"] = SYNTHETIC_KEY


# --------------------------------------------------------------------------- #
# Sidebar – data source
# --------------------------------------------------------------------------- #
st.sidebar.title("🦠 COVID-19 Explorer")
st.sidebar.header("1 · Data")
source = st.sidebar.radio("Source", SOURCES, key="source")

def load_default():
    """First bundled dataset that loads (real JHU data, then the synthetic demo)."""
    problems = []
    for key in dl.BUNDLED_DATASETS:
        try:
            return load_bundled(key)
        except dl.DataValidationError as exc:
            problems.append(str(exc))
    st.error("No bundled dataset could be loaded:\n\n- " + "\n- ".join(problems))
    st.stop()


load_error = None
try:
    if source == SRC_UPLOAD:
        uploaded = st.sidebar.file_uploader("CSV file", type=["csv"])
        with st.sidebar.expander("Expected columns"):
            st.markdown(
                "**Required:** `date`, `region` (or `country`), and `new_cases` and/or `new_deaths`.  \n"
                "**Optional:** `iso3`, `continent`, `age_group`, `sex`, `population` "
                "(population of that region/age/sex row).  \n\n"
                "Common aliases (WHO, Our World in Data, …) are recognised, and Johns Hopkins "
                "*wide* time-series files are converted automatically."
            )
            st.download_button("Download a template", dl.template_csv(), "covid_template.csv", "text/csv")
        if uploaded is None:
            st.info("⬅️ Upload a CSV in the sidebar – showing a bundled dataset meanwhile.")
            df, info = load_default()
        else:
            df, info = load_upload(uploaded.getvalue(), uploaded.name)
    else:
        df, info = load_bundled(source)
except dl.DataValidationError as exc:
    load_error = str(exc)
if load_error:
    st.error(f"Could not load the selected data: {load_error}")
    df, info = load_default()

# --------------------------------------------------------------------------- #
# Sidebar – filters
# --------------------------------------------------------------------------- #
st.sidebar.header("2 · Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Pick an end date to complete the range.")
    st.stop()

sel_continents: list = []
region_pool = sorted(df["region"].unique())
if info.has_continent:
    sel_continents = st.sidebar.multiselect(
        "Continent", sorted(df["continent"].unique()), placeholder="All continents"
    )
    if sel_continents:
        region_pool = sorted(df.loc[df["continent"].isin(sel_continents), "region"].unique())
sel_regions = st.sidebar.multiselect("Country / region", region_pool, placeholder="All regions")

sel_ages: list = []
sel_sexes: list = []
if info.has_age:
    sel_ages = st.sidebar.multiselect("Age group", info.age_order, placeholder="All ages")
if info.has_sex:
    sel_sexes = st.sidebar.multiselect("Sex", sorted(df["sex"].unique()), placeholder="All")

st.sidebar.header("3 · Measure")
metrics = [m for m, ok in (("Cases", info.has_cases), ("Deaths", info.has_deaths)) if ok]
metric = st.sidebar.radio("Metric", metrics, horizontal=True)
if info.has_population:
    per_capita = st.sidebar.radio("Normalisation", ["Total count", "Per 100,000 population"]) != "Total count"
else:
    per_capita = False
    st.sidebar.caption("Per-100k needs a complete `population` column.")
default_window = 7 if info.freq_days == 1 else 3 if info.freq_days == 7 else 1
smooth = st.sidebar.slider(
    f"Smoothing window (data points; data is per {info.freq_label})", 1, 14, default_window,
    help="Rolling mean applied in the Trends tab.",
)

# --------------------------------------------------------------------------- #
# Apply filters
# --------------------------------------------------------------------------- #
fdf = dp.apply_filters(df, *date_range, sel_continents, sel_regions, sel_ages, sel_sexes)
if fdf.empty:
    st.warning("No data matches the current filters – widen the date range or clear a filter.")
    st.stop()

base_col = dp.METRIC_COLUMNS[metric]
vcol = dp.value_column(metric, per_capita)
vlabel = dp.value_label(metric, per_capita)

# --------------------------------------------------------------------------- #
# Header, data provenance, KPIs
# --------------------------------------------------------------------------- #
st.title("COVID-19 spread & demographics")
(st.warning if info.is_synthetic else st.info)(f"**Data source – {info.name}.** {info.note}")

k = dp.summary_kpis(fdf)
cards = []
if info.has_cases:
    cards.append(("Total cases", dp.compact_number(k["cases"]), None))
if info.has_deaths:
    cards.append(("Total deaths", dp.compact_number(k["deaths"]), None))
if info.has_cases and info.has_deaths:
    cards.append(("Deaths / cases", "–" if pd.isna(k["cfr_pct"]) else f"{k['cfr_pct']:.2f}%", None))
if info.has_population:
    cards.append((f"{metric} per 100k", dp.compact_number(k[f"{base_col.replace('new_', '')}_per_100k"]), None))
change = k[f"change_{base_col}_pct"]
cards.append((
    f"Latest {info.freq_label}: {metric.lower()}",
    dp.compact_number(k[f"latest_{base_col}"]),
    None if pd.isna(change) else f"{change:+.1f}% vs previous {info.freq_label}",
))
if k["peak_date"] is not None and info.has_cases:
    cards.append((f"Peak cases ({k['peak_date']:%d %b %Y})", dp.compact_number(k["peak_cases"]), None))
for col, (title, value, delta) in zip(st.columns(len(cards)), cards):
    col.metric(title, value, delta, delta_color="inverse")  # rising = red

tab_map, tab_demo, tab_trend, tab_data = st.tabs(["🗺️ Map", "👥 Demographics", "📈 Trends", "📋 Data & summary"])

# --------------------------------------------------------------------------- #
# Tab 1 – choropleth map
# --------------------------------------------------------------------------- #
with tab_map:
    st.subheader(f"{vlabel} by region")
    c1, c2, c3 = st.columns([1, 1, 2])
    animate = c1.checkbox("Animate by month", help="Monthly totals, one frame per month.")
    log_scale = c2.checkbox("Log colour scale", value=not per_capita, help="Stops large countries dominating the colours.")

    with c3.expander("Sub-national map (optional GeoJSON)"):
        gj_file = st.file_uploader("GeoJSON polygons", type=["geojson", "json"], key="geojson")
        gj_key = st.text_input("Feature id key", "properties.name", help="Path to the property that holds the region name.")
    geojson = None
    if gj_file is not None:
        try:
            geojson = json.load(gj_file)
        except json.JSONDecodeError:
            st.error("That file is not valid JSON – using the world map instead.")

    use_iso3 = info.has_iso3
    common = dict(use_iso3=use_iso3, geojson=geojson, featureidkey=gj_key, log_scale=log_scale)
    if animate:
        frames = dp.monthly_region_values(fdf, base_col, per_capita)
        fig = viz.choropleth_map(frames, "value", vlabel, animation_col="month", **common)
    else:
        by_region = dp.aggregate_totals(fdf, ["region", "iso3"])
        fig = viz.choropleth_map(
            by_region, vcol, vlabel, hover_cols={"new_cases": ":,.0f", "new_deaths": ":,.0f"}, **common
        )
    show(fig, "map")
    if not use_iso3 and geojson is None:
        st.caption("ISO-3 codes are missing, so regions are matched by name; unrecognised names stay blank.")

    st.markdown("**Top regions**")
    ranking = dp.aggregate_totals(fdf, ["region"]).sort_values(vcol, ascending=False).head(15)
    st.dataframe(
        ranking[["region", "new_cases", "new_deaths"] + (["cases_per_100k", "deaths_per_100k"] if info.has_population else [])],
        hide_index=True, width="stretch",
        column_config={
            "region": "Region",
            "new_cases": st.column_config.NumberColumn("Cases", format="%d"),
            "new_deaths": st.column_config.NumberColumn("Deaths", format="%d"),
            "cases_per_100k": st.column_config.NumberColumn("Cases / 100k", format="%.1f"),
            "deaths_per_100k": st.column_config.NumberColumn("Deaths / 100k", format="%.2f"),
        },
    )

# --------------------------------------------------------------------------- #
# Tab 2 – demographics
# --------------------------------------------------------------------------- #
with tab_demo:
    if not (info.has_age or info.has_sex):
        st.info(
            "This dataset has no age or sex columns, so demographic breakdowns are unavailable. "
            "Upload a file with `age_group` and/or `sex`, or explore the synthetic demo."
        )
        st.button("Switch to the synthetic demographic demo", on_click=use_synthetic_demo)
    else:
        if per_capita:
            st.caption("Rates use the population of each age/sex group, i.e. age-specific incidence.")
        age_df = dp.sort_by_age(dp.aggregate_totals(fdf, ["age_group"]), info.age_order) if info.has_age else None
        sex_df = dp.aggregate_totals(fdf, ["sex"]) if info.has_sex else None
        both_df = (
            dp.sort_by_age(dp.aggregate_totals(fdf, ["age_group", "sex"]), info.age_order)
            if info.has_age and info.has_sex else None
        )

        left, right = st.columns(2)
        if age_df is not None:
            with left:
                st.markdown(f"**{vlabel} by age group**")
                show(viz.age_bar(age_df, vcol, vlabel), "age_bar")
        if sex_df is not None:
            with right:
                st.markdown(f"**{metric} by sex**")
                show(viz.sex_donut(sex_df, base_col, metric), "sex_donut")

        if both_df is not None:
            left, right = st.columns(2)
            with left:
                st.markdown("**Age × sex**")
                show(viz.age_sex_bars(both_df, vcol, vlabel), "age_sex")
            with right:
                st.markdown("**Age-sex pyramid**")
                if {"Male", "Female"} <= set(both_df["sex"]):
                    show(viz.population_pyramid(both_df, vcol, vlabel), "pyramid")
                else:
                    st.info("The pyramid needs both Male and Female rows.")

        if age_df is not None and info.has_cases and info.has_deaths:
            st.markdown("**Deaths as a percentage of cases, by age group**")
            show(viz.cfr_bar(age_df), "cfr")
            st.caption("Crude ratio of reported deaths to reported cases – not an infection-fatality rate.")

    st.markdown("---")
    st.markdown("**Location breakdown**")
    n_top = st.slider("Number of regions", 5, 25, 10, key="top_n_regions")
    region_totals = dp.aggregate_totals(fdf, ["region"])
    show(viz.top_regions_bar(region_totals, vcol, vlabel, n_top), "top_regions")

# --------------------------------------------------------------------------- #
# Tab 3 – trends
# --------------------------------------------------------------------------- #
with tab_trend:
    breakdowns = {"Combined selection": None, "By region": "region"}
    if info.has_continent:
        breakdowns["By continent"] = "continent"
    if info.has_age:
        breakdowns["By age group"] = "age_group"
    if info.has_sex:
        breakdowns["By sex"] = "sex"

    t1, t2, t3 = st.columns([3, 2, 1])
    view = t1.radio("Break down", list(breakdowns), horizontal=True)
    mode = t2.radio("Show", [f"New per {info.freq_label}", "Cumulative"], horizontal=True)
    index_peak = t3.checkbox("Index to peak", help="Rescale each line so its own maximum = 100.")
    group_col = breakdowns[view]
    top_n = None
    if group_col == "region":
        top_n = st.slider("Show top N regions", 1, 20, 8, key="trend_top_n")

    cumulative = mode == "Cumulative"
    wide, raw = dp.build_trend(
        fdf, base_col, group_col, per_capita=per_capita, cumulative=cumulative, index_to_peak=index_peak,
        window=smooth, top_n=top_n, column_order=info.age_order if group_col == "age_group" else None,
    )
    y_label = "% of own peak" if index_peak else vlabel
    st.markdown(f"**{metric} – {mode.lower()}{'' if cumulative or smooth == 1 else f' ({smooth}-point rolling mean)'}**")
    show(viz.trend_lines(wide, y_label, raw=raw), "trend")

    if info.has_cases and info.has_deaths:
        st.markdown("**Cases vs deaths** (each rescaled to its own peak = 100; combined selection)")
        show(viz.trend_lines(dp.cases_vs_deaths(fdf, smooth), "% of own peak", height=340), "cases_vs_deaths")
        st.caption("Deaths typically lag cases by a couple of weeks; the offset between the curves shows it.")

# --------------------------------------------------------------------------- #
# Tab 4 – summary statistics, cleaning log, raw data
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Summary statistics by region")
    summary = dp.region_summary(fdf, peak_col=base_col)
    cols = ["region", "new_cases", "new_deaths"]
    if info.has_cases and info.has_deaths:
        cols.append("cfr_pct")
    if info.has_population:
        cols += ["population", "cases_per_100k", "deaths_per_100k"]
    cols += ["peak_date", "peak_value"]
    st.dataframe(
        summary[cols], hide_index=True, width="stretch",
        column_config={
            "region": "Region",
            "new_cases": st.column_config.NumberColumn("Cases", format="%d"),
            "new_deaths": st.column_config.NumberColumn("Deaths", format="%d"),
            "cfr_pct": st.column_config.NumberColumn("Deaths/cases %", format="%.2f"),
            "population": st.column_config.NumberColumn("Population", format="%d"),
            "cases_per_100k": st.column_config.NumberColumn("Cases / 100k", format="%.1f"),
            "deaths_per_100k": st.column_config.NumberColumn("Deaths / 100k", format="%.2f"),
            "peak_date": st.column_config.DateColumn("Peak period", format="YYYY-MM-DD"),
            "peak_value": st.column_config.NumberColumn(f"Peak {metric.lower()}", format="%d"),
        },
    )

    st.subheader("Distribution of per-record values")
    st.dataframe(fdf[["new_cases", "new_deaths"]].describe().T, width="stretch")

    with st.expander("Data cleaning log"):
        for line in info.report:
            st.markdown(f"- {line}")

    st.subheader("Filtered data")
    st.caption(f"{len(fdf):,} rows – previewing the first 1,000.")
    st.dataframe(fdf.head(1000), hide_index=True, width="stretch")
    st.download_button("⬇️ Download filtered data (CSV)", fdf.to_csv(index=False).encode("utf-8"),
                       "covid_filtered.csv", "text/csv")

st.caption(
    "Reported counts depend on testing, case definitions and reporting delays, and are not comparable "
    "one-to-one across countries. Use for exploration, not for clinical or policy decisions."
)
