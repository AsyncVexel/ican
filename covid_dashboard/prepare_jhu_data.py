"""
prepare_jhu_data.py
===================
OFFLINE helper that converts the three raw Johns Hopkins CSSE files into the compact
weekly file the app ships with (`data/jhu_global_weekly.csv`).  It never touches the
network – download the files yourself first (see README) and pass their paths:

    python prepare_jhu_data.py \
        --confirmed time_series_covid19_confirmed_global.csv \
        --deaths    time_series_covid19_deaths_global.csv \
        --lookup    UID_ISO_FIPS_LookUp_Table.csv

Processing:
  * provinces are summed to country level (JHU "Country/Region")
  * cumulative totals are made monotone (running max) so weekly increments sum back to
    the highest cumulative total JHU reported (within ~0.001% of the final published one)
  * daily series are aggregated to weeks ending Sunday (the last week may be partial)
  * ISO-3 code and population are joined from JHU's lookup table (country-level rows);
    entries without an ISO code (cruise ships, Olympic teams) are dropped

Data: Johns Hopkins University CSSE COVID-19 Data Repository, CC BY 4.0
      https://github.com/CSSEGISandData/COVID-19
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_loader import COUNTRY_NAME_FIXES, jhu_cumulative_matrix, normalise_column_name


def weekly_increments(path: Path) -> tuple[pd.DataFrame, int]:
    """Read a JHU cumulative file -> (week x country matrix of new counts, n_corrections)."""
    raw = pd.read_csv(path)
    raw.columns = [normalise_column_name(c) for c in raw.columns]
    cumulative, corrections = jhu_cumulative_matrix(raw)
    weekly_total = cumulative.resample("W-SUN").last()      # cumulative at end of each week
    weekly_new = weekly_total.diff()
    weekly_new.iloc[0] = weekly_total.iloc[0]
    return weekly_new, corrections


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirmed", required=True, type=Path)
    ap.add_argument("--deaths", required=True, type=Path)
    ap.add_argument("--lookup", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=here / "data" / "jhu_global_weekly.csv")
    args = ap.parse_args()

    cases, c_fix = weekly_increments(args.confirmed)
    deaths, d_fix = weekly_increments(args.deaths)
    print(f"Monotone corrections: cases={c_fix:,}, deaths={d_fix:,} country-days")

    long = (
        cases.reset_index().melt(id_vars="date", var_name="jhu_name", value_name="new_cases")
        .merge(
            deaths.reset_index().melt(id_vars="date", var_name="jhu_name", value_name="new_deaths"),
            on=["date", "jhu_name"], how="outer",
        )
        .fillna({"new_cases": 0, "new_deaths": 0})
    )

    # Country-level rows of the lookup table: no Province_State and no Admin2.
    lookup = pd.read_csv(args.lookup)
    lookup = lookup[lookup["Admin2"].isna() & lookup["Province_State"].isna()]
    lookup = lookup[["Country_Region", "iso3", "Population"]].rename(
        columns={"Country_Region": "jhu_name", "Population": "population"}
    ).drop_duplicates("jhu_name")

    merged = long.merge(lookup, on="jhu_name", how="left")
    dropped = sorted(merged.loc[merged["iso3"].isna(), "jhu_name"].unique())
    print(f"Dropped {len(dropped)} entries without ISO code: {dropped}")
    merged = merged.dropna(subset=["iso3"])

    merged["region"] = merged["jhu_name"].replace(COUNTRY_NAME_FIXES)
    out = merged[["date", "region", "iso3", "population", "new_cases", "new_deaths"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["population"] = out["population"].astype("Int64")
    out["new_cases"] = out["new_cases"].round().astype("int64")
    out["new_deaths"] = out["new_deaths"].round().astype("int64")
    out = out.sort_values(["date", "region"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out):,} rows, {out['region'].nunique()} regions -> {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")
    print(f"Totals: cases={out['new_cases'].sum():,}  deaths={out['new_deaths'].sum():,}")


if __name__ == "__main__":
    main()
