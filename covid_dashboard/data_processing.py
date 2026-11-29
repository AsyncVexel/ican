"""
data_processing.py
==================
Pure-pandas analytics on the *clean canonical table* produced by `data_loader`:
filtering, aggregation, per-100k normalisation, smoothing, KPIs and summary tables.

Population convention
---------------------
`population` is stored per stratum (region x age_group x sex).  The denominator of any
rate is therefore the sum of the populations of the strata that are *currently selected*,
which makes e.g. "cases per 100k in the 80+ group" correct rather than "cases in 80+
divided by the whole population".
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

STRATA_KEYS = ["region", "age_group", "sex"]
METRIC_COLUMNS = {"Cases": "new_cases", "Deaths": "new_deaths"}
RATE_COLUMNS = {"new_cases": "cases_per_100k", "new_deaths": "deaths_per_100k"}


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def compact_number(x: Optional[float]) -> str:
    """1234567 -> '1.23M', 0.5 -> '0.50', NaN -> '–'."""
    if x is None or pd.isna(x):
        return "–"
    ax = abs(x)
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if ax >= threshold:
            return f"{x / threshold:,.2f}".rstrip("0").rstrip(".") + suffix
    return f"{x:,.0f}" if ax >= 10 or float(x).is_integer() else f"{x:,.2f}"


def value_column(metric: str, per_capita: bool) -> str:
    """('Cases', True) -> 'cases_per_100k';  ('Deaths', False) -> 'new_deaths'."""
    base = METRIC_COLUMNS[metric]
    return RATE_COLUMNS[base] if per_capita else base


def value_label(metric: str, per_capita: bool) -> str:
    return f"{metric} per 100,000" if per_capita else f"{metric} (count)"


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def apply_filters(
    df: pd.DataFrame,
    start,
    end,
    continents: Sequence[str] = (),
    regions: Sequence[str] = (),
    age_groups: Sequence[str] = (),
    sexes: Sequence[str] = (),
) -> pd.DataFrame:
    """Date range is inclusive; an empty list for any other filter means 'no restriction'."""
    mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    if continents:
        mask &= df["continent"].isin(continents)
    if regions:
        mask &= df["region"].isin(regions)
    if age_groups:
        mask &= df["age_group"].isin(age_groups)
    if sexes:
        mask &= df["sex"].isin(sexes)
    return df.loc[mask]


# --------------------------------------------------------------------------- #
# Population / rates
# --------------------------------------------------------------------------- #
def population_by(df: pd.DataFrame, by: Sequence[str]):
    """
    Sum of stratum populations of the rows in `df`, grouped by `by`
    (a Series), or a single float when `by` is empty.  NaN if unknown.
    """
    strata = df.drop_duplicates(STRATA_KEYS)
    if not by:
        return strata["population"].sum(min_count=1)
    return strata.groupby(list(by))["population"].sum(min_count=1)


def add_rates(totals: pd.DataFrame) -> pd.DataFrame:
    """Add cases/deaths per 100k and case-fatality (%) columns to an aggregated table."""
    out = totals.copy()
    pop = out["population"].where(out["population"] > 0)
    out["cases_per_100k"] = out["new_cases"] / pop * 1e5
    out["deaths_per_100k"] = out["new_deaths"] / pop * 1e5
    out["cfr_pct"] = out["new_deaths"] / out["new_cases"].where(out["new_cases"] > 0) * 100
    return out


def aggregate_totals(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Total cases/deaths (+ population and rates) for each combination of the `by` columns."""
    by = list(by)
    totals = df.groupby(by, as_index=False)[["new_cases", "new_deaths"]].sum()
    pop = population_by(df, by).rename("population").reset_index()
    return add_rates(totals.merge(pop, on=by, how="left"))


def sort_by_age(df: pd.DataFrame, age_order: Sequence[str], col: str = "age_group") -> pd.DataFrame:
    """Order rows by the natural age order (0-9, 10-19, ... 80+)."""
    rank = {a: i for i, a in enumerate(age_order)}
    return df.assign(_rank=df[col].map(rank)).sort_values("_rank", kind="stable").drop(columns="_rank")


# --------------------------------------------------------------------------- #
# KPIs and summary tables
# --------------------------------------------------------------------------- #
def summary_kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for the current selection."""
    by_date = df.groupby("date")[["new_cases", "new_deaths"]].sum().sort_index()
    cases, deaths = float(df["new_cases"].sum()), float(df["new_deaths"].sum())
    pop = population_by(df, [])
    kpis = {
        "cases": cases,
        "deaths": deaths,
        "cfr_pct": deaths / cases * 100 if cases > 0 else np.nan,
        "population": pop,
        "cases_per_100k": cases / pop * 1e5 if pop and pop > 0 else np.nan,
        "deaths_per_100k": deaths / pop * 1e5 if pop and pop > 0 else np.nan,
        "n_regions": int(df["region"].nunique()),
        "peak_date": by_date["new_cases"].idxmax() if cases > 0 else None,
        "peak_cases": float(by_date["new_cases"].max()),
    }
    for col in ("new_cases", "new_deaths"):
        latest = float(by_date[col].iloc[-1])
        prev = float(by_date[col].iloc[-2]) if len(by_date) > 1 else np.nan
        kpis[f"latest_{col}"] = latest
        kpis[f"change_{col}_pct"] = (latest - prev) / prev * 100 if prev and prev > 0 else np.nan
    return kpis


def region_summary(df: pd.DataFrame, peak_col: str = "new_cases") -> pd.DataFrame:
    """One row per region: totals, rates, CFR and the date/size of the peak period."""
    totals = aggregate_totals(df, ["region"])
    wide = df.pivot_table(index="date", columns="region", values=peak_col, aggfunc="sum", fill_value=0)
    peaks = pd.DataFrame({"peak_date": wide.idxmax(), "peak_value": wide.max()})
    peaks = peaks.rename_axis("region").reset_index()
    return totals.merge(peaks, on="region", how="left").sort_values(peak_col, ascending=False)


# --------------------------------------------------------------------------- #
# Time series
# --------------------------------------------------------------------------- #
def build_trend(
    df: pd.DataFrame,
    metric_col: str,
    group_col: Optional[str] = None,
    *,
    per_capita: bool = False,
    cumulative: bool = False,
    index_to_peak: bool = False,
    window: int = 1,
    top_n: Optional[int] = None,
    column_order: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a wide table (index = date, one column per series) ready for plotting.

    Order of operations:  aggregate -> per-100k -> keep top-N -> cumulative OR rolling mean
                          -> index to peak (=100).
    Returns (plotted, unsmoothed) – the latter lets the chart draw the raw series faintly.
    """
    if group_col is None:
        wide = df.groupby("date")[metric_col].sum().to_frame("Selection")
        pops = pd.Series({"Selection": population_by(df, [])}, dtype=float)
    else:
        wide = df.pivot_table(index="date", columns=group_col, values=metric_col, aggfunc="sum", fill_value=0)
        pops = population_by(df, [group_col])
    wide = wide.sort_index()
    wide.columns.name = None

    if per_capita:
        denominators = pops.where(pops > 0).reindex(wide.columns)
        wide = wide.div(denominators, axis="columns") * 1e5

    if top_n and wide.shape[1] > top_n:
        wide = wide[wide.sum().nlargest(top_n).index]
    if column_order is not None:
        wide = wide[[c for c in column_order if c in wide.columns]]

    raw = wide.copy()
    if cumulative:
        wide = wide.cumsum()
        raw = wide
    elif window > 1:
        wide = wide.rolling(window, min_periods=1).mean()

    if index_to_peak:
        peak = wide.max().replace(0, np.nan)
        wide, raw = wide.div(peak, axis="columns") * 100, raw.div(peak, axis="columns") * 100
    return wide, raw


def cases_vs_deaths(df: pd.DataFrame, window: int = 1) -> pd.DataFrame:
    """Combined-selection cases and deaths, each smoothed and scaled to its own peak (=100)."""
    wide = pd.concat(
        {"Cases": df.groupby("date")["new_cases"].sum(), "Deaths": df.groupby("date")["new_deaths"].sum()},
        axis=1,
    ).sort_index()
    smooth = wide.rolling(max(window, 1), min_periods=1).mean()
    return smooth.div(smooth.max().replace(0, np.nan), axis="columns") * 100


def monthly_region_values(df: pd.DataFrame, metric_col: str, per_capita: bool) -> pd.DataFrame:
    """Region x month table in long form (columns region, iso3, month, value) for map animation."""
    month = df["date"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m")
    wide = df.assign(month=month).pivot_table(
        index=["region", "iso3"], columns="month", values=metric_col, aggfunc="sum", fill_value=0
    )
    if per_capita:
        pops = population_by(df, ["region"]).where(lambda s: s > 0)
        denominators = pops.reindex(wide.index.get_level_values("region")).to_numpy()
        wide = wide.div(denominators, axis=0) * 1e5
    long = wide.reset_index().melt(id_vars=["region", "iso3"], var_name="month", value_name="value")
    return long.sort_values(["month", "region"]).reset_index(drop=True)
