"""
data_loader.py
==============
Everything needed to get a CSV into the app's *canonical schema*:

    date        datetime64   reporting date (day or week-ending)
    region      str          country / region name
    iso3        str          ISO-3166 alpha-3 code ("" if unknown)
    continent   str          continent / super-region ("Unknown" if absent)
    age_group   str          e.g. "0-9", "80+"  ("All" if the data has no ages)
    sex         str          "Male" / "Female" / ... ("All" if no sex split)
    population  float        population of the (region, age_group, sex) stratum (NaN if unknown)
    new_cases   float        cases reported in the period
    new_deaths  float        deaths reported in the period

Only `date`, `region` and at least one of `new_cases` / `new_deaths` are required in
the input.  Column names are matched case-insensitively against a list of common
aliases, so files from WHO, Our World in Data and similar sources load without edits.
The Johns Hopkins "wide" time-series layout (one column per date, cumulative counts)
is detected and converted automatically.

This module is pure pandas – it does not import Streamlit, so it can be unit-tested
or used in notebooks.  No network access is performed anywhere in this module.
"""
from __future__ import annotations

import io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# --------------------------------------------------------------------------- #
# Bundled datasets (selectable in the sidebar)
# --------------------------------------------------------------------------- #
BUNDLED_DATASETS = {
    "JHU CSSE – real data (country level)": {
        "path": DATA_DIR / "jhu_global_weekly.csv",
        "synthetic": False,
        "note": (
            "Weekly new cases and deaths per country derived from the Johns Hopkins University "
            "CSSE COVID-19 Data Repository (CC BY 4.0; data runs to 9 Mar 2023). Population from "
            "JHU's lookup table. This source has **no age or sex breakdown**."
        ),
    },
    "Synthetic demographic demo": {
        "path": DATA_DIR / "sample_demographics_synthetic.csv",
        "synthetic": True,
        "note": (
            "**Synthetic data** – invented numbers with realistic *shapes* (waves, age gradient in "
            "fatality, sex differences) so the demographic views can be demonstrated. "
            "Not real case counts."
        ),
    },
}

# --------------------------------------------------------------------------- #
# Schema configuration
# --------------------------------------------------------------------------- #
# canonical column -> accepted (normalised) input names, in priority order
COLUMN_ALIASES = {
    "date": ["date", "day", "report_date", "reporting_date", "date_reported", "daterep", "week_ending", "week_end"],
    "region": ["region", "country", "country_region", "country_territory", "location", "country_name", "area"],
    "iso3": ["iso3", "iso_code", "iso_alpha3", "alpha3", "countrycode"],  # NOT "country_code": WHO uses ISO-2 there
    "continent": ["continent", "continent_name", "who_region"],
    "age_group": ["age_group", "agegroup", "age_range", "age_band", "age"],
    "sex": ["sex", "gender"],
    "population": ["population", "pop"],
    "new_cases": ["new_cases", "cases", "daily_cases", "cases_new", "newcases", "confirmed_new"],
    "new_deaths": ["new_deaths", "deaths", "daily_deaths", "deaths_new", "newdeaths"],
}

SEX_MAP = {
    "m": "Male", "male": "Male", "man": "Male", "men": "Male", "males": "Male",
    "f": "Female", "female": "Female", "woman": "Female", "women": "Female", "females": "Female",
    "all": "All", "total": "All", "both": "All", "both sexes": "All", "": "All",
    "other": "Other/Unknown", "unknown": "Other/Unknown", "u": "Other/Unknown",
    "x": "Other/Unknown", "nd": "Other/Unknown", "n/a": "Other/Unknown",
}

# Names that appear in some public files but are not countries (aggregates would double count).
AGGREGATE_REGION_NAMES = {
    "world", "europe", "asia", "africa", "north america", "south america", "oceania",
    "european union", "international", "high income", "upper middle income", "lower middle income",
    "low income", "high-income countries", "upper-middle-income countries",
    "lower-middle-income countries", "low-income countries", "global", "other",
}
_OWID_AGGREGATE_PREFIX = "OWID_"
_OWID_REAL_COUNTRIES = {"OWID_KOS"}  # Kosovo is a real region

# JHU / WHO spellings that plotly's "country names" matching does not understand.
COUNTRY_NAME_FIXES = {
    "US": "United States",
    "Korea, South": "South Korea",
    "Korea, North": "North Korea",
    "Taiwan*": "Taiwan",
    "Burma": "Myanmar",
    "Czechia": "Czech Republic",
    "Russian Federation": "Russia",
    "United States of America": "United States",
    "Viet Nam": "Vietnam",
}

_DATE_COL_RE = re.compile(r"^\d{1,2}_\d{1,2}_\d{2,4}$")  # "1_22_20" (normalised JHU header)


class DataValidationError(ValueError):
    """Raised when an input file cannot be mapped onto the canonical schema."""


@dataclass
class DatasetInfo:
    """Metadata about a loaded dataset – drives which UI controls are shown."""

    name: str
    is_synthetic: bool = False
    note: str = ""
    has_cases: bool = True
    has_deaths: bool = True
    has_age: bool = False
    has_sex: bool = False
    has_population: bool = False
    has_iso3: bool = False
    has_continent: bool = False
    freq_days: int = 1
    freq_label: str = "day"
    age_order: list = field(default_factory=list)
    report: list = field(default_factory=list)  # human-readable cleaning log


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def normalise_column_name(name: object) -> str:
    """'Country/Region' -> 'country_region', ' New Cases ' -> 'new_cases'."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def read_csv_flexible(source: Union[str, Path, bytes]) -> pd.DataFrame:
    """Read a CSV from a path or raw bytes, trying common encodings and delimiters."""
    for encoding in ("utf-8-sig", "latin-1"):
        for sep in (",", ";", "\t"):
            try:
                buffer = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
                df = pd.read_csv(buffer, sep=sep, encoding=encoding, low_memory=False)
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                continue
            if df.shape[1] > 1:
                return df
    raise DataValidationError(
        "Could not parse the file as CSV (tried UTF-8/Latin-1 with comma, semicolon and tab separators)."
    )


def _clean_text(series: pd.Series, default: str = "") -> pd.Series:
    """Strip whitespace and turn NaN-like strings into `default`."""
    s = series.fillna("").astype(str).str.strip()
    s = s.mask(s.str.lower().isin({"nan", "none", "<na>", "null"}), "")
    return s.replace("", default)


def _normalise_age(value: str) -> str:
    """'0 to 9 years' / '0–9' -> '0-9';  '80 and over' -> '80+';  'Total' -> 'All'."""
    v = value.strip().replace("–", "-").replace("—", "-")
    low = v.lower()
    if low in {"all", "total", "all ages", "overall", ""}:
        return "All"
    if low in {"unknown", "unk", "n/a", "not stated"}:
        return "Unknown"
    v = re.sub(r"\s*(years?|yrs?|y)$", "", v, flags=re.I)
    v = re.sub(r"\s+to\s+", "-", v, flags=re.I)
    v = re.sub(r"\s*-\s*", "-", v)
    m = re.fullmatch(r"(\d+)\s*(\+|and over|and older|or older|plus)", v, flags=re.I)
    return f"{m.group(1)}+" if m else v


def age_sort_key(label: str) -> tuple:
    """Sort '0-9' < '10-19' < ... < '80+' numerically; 'All'/'Unknown' last."""
    m = re.match(r"\d+", label)
    return (0, int(m.group())) if m else (1, label)


def detect_frequency(dates: pd.Series) -> tuple[int, str]:
    """Median spacing between distinct dates -> (days, human label)."""
    unique = pd.Series(dates.unique()).sort_values()
    if len(unique) < 2:
        return 1, "day"
    days = int(max(1, round(unique.diff().dropna().dt.days.median())))
    if days == 1:
        return 1, "day"
    if days == 7:
        return 7, "week"
    if 28 <= days <= 31:
        return days, "month"
    return days, f"{days}-day period"


# --------------------------------------------------------------------------- #
# Johns Hopkins "wide" layout
# --------------------------------------------------------------------------- #
def is_jhu_wide(df: pd.DataFrame) -> bool:
    """True if columns look like JHU CSSE time series (one column per date)."""
    n_dates = sum(bool(_DATE_COL_RE.match(c)) for c in df.columns)
    return n_dates >= 10 and "country_region" in df.columns


def jhu_cumulative_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Collapse a JHU wide table (columns already normalised) into a
    `date x country` matrix of *cumulative* counts.

    JHU occasionally revises totals downwards.  We enforce a monotone series with a
    running maximum, so summing the daily/weekly increments gives the highest cumulative
    total ever reported (naively clipping negative differences would inflate it further).
    Returns (matrix, number_of_country_days_that_needed_correction).
    """
    date_cols = [c for c in df.columns if _DATE_COL_RE.match(c)]
    values = df[date_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    by_country = values.groupby(df["country_region"]).sum()
    by_country.columns = pd.to_datetime(
        [c.replace("_", "/") for c in date_cols], format="mixed", errors="coerce"
    )
    matrix = by_country.T.sort_index()
    matrix = matrix[matrix.index.notna()]
    monotone = matrix.cummax()
    corrections = int((monotone != matrix).sum().sum())
    monotone.index.name = "date"
    monotone.columns.name = None
    return monotone, corrections


def _jhu_wide_to_long(df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, int]:
    """JHU cumulative wide table -> long table of daily increments in column `metric`."""
    cumulative, corrections = jhu_cumulative_matrix(df)
    daily = cumulative.diff()
    daily.iloc[0] = cumulative.iloc[0]  # first reporting day carries the initial total
    long = daily.reset_index().melt(id_vars="date", var_name="region", value_name=metric)
    return long, corrections


# --------------------------------------------------------------------------- #
# Cleaning / normalisation pipeline
# --------------------------------------------------------------------------- #
def _rename_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns and alias not in mapping:
                mapping[alias] = canonical
                break
    return df.rename(columns=mapping)


def clean_dataset(raw: pd.DataFrame, metric_hint: str = "cases") -> tuple[pd.DataFrame, list[str], dict]:
    """
    Validate and clean `raw`, returning (clean_df, report_lines, flags).

    Cleaning steps (each one is logged in `report_lines` when it changes anything):
      1. normalise headers, detect JHU wide layout, map aliases to canonical names
      2. trim text, standardise country names, ISO-3 codes, sex and age labels
      3. parse dates (month-first, falling back to day-first), drop unparseable rows
      4. coerce counts to numbers; blank -> 0; negative corrections -> 0
      5. drop aggregate rows (World, continents, income groups ...) that would double count
      6. merge duplicate rows (same date/region/age/sex) by summing counts
      7. make iso3 / continent / population consistent within each region
    """
    report: list[str] = []
    df = raw.copy()
    df.columns = [normalise_column_name(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    # -- 1. layout & column names ------------------------------------------
    if is_jhu_wide(df):
        metric = "new_deaths" if metric_hint == "deaths" else "new_cases"
        df, corrections = _jhu_wide_to_long(df, metric)
        report.append(
            f"Detected Johns Hopkins wide layout → converted cumulative counts to daily `{metric}`."
        )
        if corrections:
            report.append(f"{corrections:,} country-days where cumulative totals decreased were corrected.")
    df = _rename_to_canonical(df)

    missing = [c for c in ("date", "region") if c not in df.columns]
    if missing or not ({"new_cases", "new_deaths"} & set(df.columns)):
        raise DataValidationError(
            "Missing required columns. Need a date column, a region/country column and at least one of "
            "cases/deaths. Found columns: " + ", ".join(df.columns[:15])
        )

    has_cases, has_deaths = "new_cases" in df.columns, "new_deaths" in df.columns
    n_input = len(df)

    # -- 2. text columns ------------------------------------------------------
    region = _clean_text(df["region"])
    keep = region != ""
    if (~keep).any():
        report.append(f"Dropped {int((~keep).sum()):,} rows with an empty region.")
    df = df.loc[keep].copy()
    df["region"] = region[keep].replace(COUNTRY_NAME_FIXES)

    iso_raw = _clean_text(df["iso3"]).str.upper() if "iso3" in df.columns else pd.Series("", index=df.index)
    df["iso3"] = iso_raw.where(iso_raw.str.fullmatch(r"[A-Z]{3}"), "")  # discard ISO-2 / junk

    df["continent"] = _clean_text(df["continent"], "Unknown") if "continent" in df.columns else "Unknown"
    df["age_group"] = (
        _clean_text(df["age_group"], "All").map(_normalise_age) if "age_group" in df.columns else "All"
    )
    if "sex" in df.columns:
        raw_sex = _clean_text(df["sex"])
        df["sex"] = raw_sex.str.lower().map(SEX_MAP).fillna(raw_sex.str.title())
    else:
        df["sex"] = "All"

    # -- 5. aggregate rows -------------------------------------------------------
    is_aggregate = df["region"].str.lower().isin(AGGREGATE_REGION_NAMES)
    is_aggregate |= iso_raw.str.startswith(_OWID_AGGREGATE_PREFIX) & ~iso_raw.isin(_OWID_REAL_COUNTRIES)
    if is_aggregate.any():
        report.append(
            f"Dropped {int(is_aggregate.sum()):,} aggregate rows (World / continents / income groups) "
            "to avoid double counting."
        )
        df = df.loc[~is_aggregate].copy()

    # -- 3. dates ---------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(df["date"], errors="coerce")
        if parsed.isna().any():
            alt = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
            if alt.isna().sum() < parsed.isna().sum():
                parsed = alt
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    bad_dates = parsed.isna()
    if bad_dates.any():
        report.append(f"Dropped {int(bad_dates.sum()):,} rows with unparseable dates.")
    df = df.loc[~bad_dates].copy()
    df["date"] = parsed[~bad_dates].dt.normalize()
    if df.empty:
        raise DataValidationError("No valid rows remain after cleaning (check the date and region columns).")

    # -- 4. numbers ---------------------------------------------------------------
    for col in ("new_cases", "new_deaths"):
        if col not in df.columns:
            df[col] = 0.0
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        n_blank, n_neg = int(num.isna().sum()), int((num < 0).sum())
        if n_blank:
            report.append(f"`{col}`: {n_blank:,} blank/non-numeric values set to 0.")
        if n_neg:
            report.append(f"`{col}`: {n_neg:,} negative (correction) values set to 0.")
        df[col] = num.fillna(0).clip(lower=0)

    if "population" in df.columns:
        pop = pd.to_numeric(df["population"], errors="coerce")
        df["population"] = pop.where(pop > 0)
    else:
        df["population"] = np.nan

    # Drop "All" rows if the same data also contains the detailed split (else double counting)
    for col in ("age_group", "sex"):
        values = set(df[col].unique())
        if "All" in values and len(values) > 1:
            n_all = int((df[col] == "All").sum())
            df = df.loc[df[col] != "All"].copy()
            report.append(f"`{col}`: dropped {n_all:,} 'All/Total' rows because detailed rows are present.")

    # -- 7 (part). consistent region attributes --------------------------------
    for col, empty in (("iso3", ""), ("continent", "Unknown")):
        known = df.loc[df[col] != empty]
        if len(known):
            best = known.groupby("region")[col].agg(lambda s: s.mode().iat[0])
            df[col] = df["region"].map(best).fillna(empty)

    # -- 6. duplicates -----------------------------------------------------------
    keys = ["date", "region", "iso3", "continent", "age_group", "sex"]
    before = len(df)
    df = df.groupby(keys, as_index=False, sort=False).agg(
        new_cases=("new_cases", "sum"), new_deaths=("new_deaths", "sum"), population=("population", "max")
    )
    if len(df) < before:
        report.append(f"Merged {before - len(df):,} duplicate rows (same date/region/age/sex) by summing counts.")

    # population is a static property of a stratum
    df["population"] = df.groupby(["region", "age_group", "sex"])["population"].transform("max")

    df = df.sort_values(["date", "region", "age_group", "sex"]).reset_index(drop=True)

    flags = {
        "has_cases": has_cases,
        "has_deaths": has_deaths,
        "has_age": bool(set(df["age_group"].unique()) - {"All"}),
        "has_sex": bool(set(df["sex"].unique()) - {"All"}),
        "has_population": bool(df["population"].notna().all()),
        "has_iso3": bool((df["iso3"] != "").all()),
        "has_continent": bool((df["continent"] != "Unknown").any()),
    }
    if df["population"].notna().any() and not flags["has_population"]:
        report.append("Population is missing for some regions → per-100k measures are disabled.")
    if not flags["has_iso3"]:
        report.append("ISO-3 codes missing for some rows → the map matches on country names instead.")
    report.insert(0, f"Loaded {n_input:,} input rows → {len(df):,} clean rows, "
                     f"{df['region'].nunique():,} regions, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}.")
    return df, report, flags


def prepare_dataset(
    raw: pd.DataFrame, name: str, *, is_synthetic: bool = False, note: str = "", metric_hint: str = "cases"
) -> tuple[pd.DataFrame, DatasetInfo]:
    """Clean `raw` and bundle the result with a DatasetInfo describing its capabilities."""
    df, report, flags = clean_dataset(raw, metric_hint=metric_hint)
    freq_days, freq_label = detect_frequency(df["date"])
    age_order = sorted(df["age_group"].unique(), key=age_sort_key)
    info = DatasetInfo(
        name=name, is_synthetic=is_synthetic, note=note, freq_days=freq_days,
        freq_label=freq_label, age_order=age_order, report=report, **flags,
    )
    return df, info


# --------------------------------------------------------------------------- #
# Public entry points used by the app
# --------------------------------------------------------------------------- #
def _find_bundled_file(path: Path) -> "Path | None":
    """Look in `data/` first, then next to the code (in case the CSV was uploaded flat)."""
    for candidate in (path, BASE_DIR / path.name):
        if candidate.exists():
            return candidate
    return None


def load_bundled_dataset(key: str) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load one of the datasets in BUNDLED_DATASETS from the local `data/` folder."""
    meta = BUNDLED_DATASETS[key]
    path: Path = meta["path"]
    found = _find_bundled_file(path)
    if found is not None:
        raw = read_csv_flexible(found)
    elif meta["synthetic"]:
        # Safety net so the app still runs if the CSV was not deployed with the code.
        try:
            from generate_sample_data import generate_sample_data
        except ImportError as exc:
            raise DataValidationError(
                f"data/{path.name} is missing and generate_sample_data.py is not in the repository."
            ) from exc
        raw = generate_sample_data()
    else:
        raise DataValidationError(
            f"Bundled file data/{path.name} was not found. Commit the whole `data/` folder to your repository."
        )
    return prepare_dataset(raw, key, is_synthetic=meta["synthetic"], note=meta["note"])


def load_uploaded_csv(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load a user-uploaded CSV (raw bytes) and clean it."""
    raw = read_csv_flexible(file_bytes)
    hint = "deaths" if "death" in file_name.lower() else "cases"
    return prepare_dataset(
        raw, f"Uploaded: {file_name}", metric_hint=hint,
        note="Your uploaded data. Review the cleaning log in the *Data & summary* tab.",
    )


def template_csv() -> str:
    """A tiny example file that shows the expected columns (values are placeholders)."""
    return (
        "date,region,iso3,continent,age_group,sex,population,new_cases,new_deaths\n"
        "2021-01-03,Region A,,Europe,0-39,Female,1000000,120,0\n"
        "2021-01-03,Region A,,Europe,0-39,Male,1000000,110,0\n"
        "2021-01-03,Region A,,Europe,40+,Female,800000,90,3\n"
        "2021-01-03,Region A,,Europe,40+,Male,750000,85,5\n"
        "2021-01-10,Region A,,Europe,0-39,Female,1000000,150,0\n"
        "2021-01-10,Region A,,Europe,0-39,Male,1000000,140,1\n"
    )
