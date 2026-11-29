"""
generate_sample_data.py
=======================
Builds a reproducible, **SYNTHETIC** COVID-19-like dataset with age and sex
breakdowns, so that every dashboard feature can be demonstrated offline.

WHY SYNTHETIC?
    Public global time series (e.g. Johns Hopkins CSSE) contain no age/sex
    strata, and national line-list sources (CDC, ONS, RKI ...) each use their
    own schema.  This generator produces data in the app's *canonical* schema
    so the demographic views have something to show.  The numbers are
    invented – region names are real, the case counts are NOT.

Output schema (one row = week x region x age group x sex):
    date, region, iso3, continent, age_group, sex, population,
    new_cases, new_deaths

Run:
    python generate_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "sample_demographics_synthetic.csv"

# (region, ISO-3, continent, approx. population, age tilt)
# age tilt > 0  -> older population structure, < 0 -> younger.
REGIONS = [
    ("United States", "USA", "North America", 332_000_000, 0.05),
    ("Canada", "CAN", "North America", 38_000_000, 0.10),
    ("Mexico", "MEX", "North America", 129_000_000, -0.12),
    ("Brazil", "BRA", "South America", 213_000_000, -0.05),
    ("Argentina", "ARG", "South America", 45_000_000, 0.00),
    ("Peru", "PER", "South America", 33_000_000, -0.10),
    ("United Kingdom", "GBR", "Europe", 67_000_000, 0.12),
    ("France", "FRA", "Europe", 67_000_000, 0.15),
    ("Germany", "DEU", "Europe", 83_000_000, 0.20),
    ("Italy", "ITA", "Europe", 59_000_000, 0.25),
    ("Spain", "ESP", "Europe", 47_000_000, 0.18),
    ("Russia", "RUS", "Europe", 146_000_000, 0.10),
    ("India", "IND", "Asia", 1_380_000_000, -0.12),
    ("Indonesia", "IDN", "Asia", 273_000_000, -0.10),
    ("Japan", "JPN", "Asia", 126_000_000, 0.30),
    ("South Korea", "KOR", "Asia", 52_000_000, 0.18),
    ("Turkey", "TUR", "Asia", 84_000_000, -0.02),
    ("Egypt", "EGY", "Africa", 102_000_000, -0.18),
    ("Nigeria", "NGA", "Africa", 206_000_000, -0.35),
    ("South Africa", "ZAF", "Africa", 59_000_000, -0.15),
    ("Australia", "AUS", "Oceania", 25_700_000, 0.08),
]

AGE_GROUPS = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
AGE_SHARE = np.array([0.12, 0.13, 0.14, 0.14, 0.13, 0.13, 0.10, 0.07, 0.04])  # sums to 1
AGE_CASE_MULT = np.array([0.45, 0.85, 1.30, 1.30, 1.20, 1.00, 0.80, 0.70, 0.80])
# Infection-fatality-style ratio per age group (deaths per case, illustrative).
AGE_FATALITY = np.array([2e-5, 5e-5, 2e-4, 5e-4, 1.4e-3, 4e-3, 1.3e-2, 4e-2, 1.2e-1])
SEXES = ["Male", "Female"]
SEX_CASE_MULT = np.array([0.95, 1.05])
SEX_FATALITY_MULT = np.array([1.35, 0.75])  # men: higher fatality


def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    """Return the synthetic dataset as a DataFrame (deterministic for a seed)."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2020-03-01", "2022-12-25", freq="W-SUN")
    n_r, n_t, n_a, n_s = len(REGIONS), len(dates), len(AGE_GROUPS), len(SEXES)
    t = np.arange(n_t)
    age_idx = np.arange(n_a)

    # ---- 1. Stratum populations: region x age x sex -----------------------
    pop = np.zeros((n_r, n_a, n_s))
    for r, (_, _, _, total, tilt) in enumerate(REGIONS):
        share = AGE_SHARE * np.exp(tilt * (age_idx - 4))
        share /= share.sum()
        female_frac = 0.5 + 0.006 * age_idx  # more women at older ages
        pop[r, :, 0] = total * share * (1 - female_frac)
        pop[r, :, 1] = total * share * female_frac

    # ---- 2. Epidemic waves per region (weekly cases per 100k) --------------
    centers = np.array([6, 36, 60, 98, 120], dtype=float)   # week index of each wave
    amps = np.array([60, 220, 140, 850, 180], dtype=float)  # peak weekly rate / 100k
    widths = np.array([3.0, 6.0, 6.0, 3.5, 5.0])
    rate = np.zeros((n_r, n_t))
    for r in range(n_r):
        c = centers + rng.normal(0, 4, centers.size)
        a = amps * rng.lognormal(0, 0.4, centers.size) * rng.lognormal(0, 0.3)
        w = widths * rng.uniform(0.8, 1.3, centers.size)
        waves = a[:, None] * np.exp(-0.5 * ((t[None, :] - c[:, None]) / w[:, None]) ** 2)
        rate[r] = 3 + waves.sum(axis=0)

    # ---- 3. Expected cases -> noisy counts ---------------------------------
    mean_cases = (
        pop[:, None, :, :] / 1e5
        * rate[:, :, None, None]
        * AGE_CASE_MULT[None, None, :, None]
        * SEX_CASE_MULT[None, None, None, :]
    )
    mean_cases *= rng.lognormal(0, 0.10, mean_cases.shape)
    cases = rng.poisson(mean_cases)

    # ---- 4. Deaths: lagged cases x age/sex fatality, falling after "vaccines"
    lagged = np.zeros_like(cases)
    lagged[:, 2:] = cases[:, :-2]
    fatality_trend = 1 - 0.65 * np.clip((t - 70) / 30, 0, 1)
    region_factor = rng.lognormal(0, 0.3, n_r)
    mean_deaths = (
        lagged
        * AGE_FATALITY[None, None, :, None]
        * SEX_FATALITY_MULT[None, None, None, :]
        * fatality_trend[None, :, None, None]
        * region_factor[:, None, None, None]
    )
    deaths = rng.poisson(mean_deaths)

    # ---- 5. Flatten to a tidy table ----------------------------------------
    ri, ti, ai, si = (
        x.ravel()
        for x in np.meshgrid(np.arange(n_r), np.arange(n_t), np.arange(n_a), np.arange(n_s), indexing="ij")
    )
    names = np.array([r[0] for r in REGIONS])
    isos = np.array([r[1] for r in REGIONS])
    conts = np.array([r[2] for r in REGIONS])

    return pd.DataFrame(
        {
            "date": dates[ti].strftime("%Y-%m-%d"),
            "region": names[ri],
            "iso3": isos[ri],
            "continent": conts[ri],
            "age_group": np.array(AGE_GROUPS)[ai],
            "sex": np.array(SEXES)[si],
            "population": pop[ri, ai, si].round().astype(int),
            "new_cases": cases[ri, ti, ai, si],
            "new_deaths": deaths[ri, ti, ai, si],
        }
    )


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_data()
    df.to_csv(OUTPUT_PATH, index=False)
    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    print(f"Wrote {len(df):,} rows ({size_mb:.1f} MB) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
