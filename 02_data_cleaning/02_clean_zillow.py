"""
Step 2.2: cleaning and reshaping for the Zillow Observed Rent Index (ZORI), ZIP level:
    data/raw/Zip_zori_uc_sfrcondomfr_sm_month.csv

Keeps NYC ZIP codes only (the five borough counties) and reshapes the
one-column-per-month layout into a long panel.

Writes to data/clean/:
    zillow_rent_monthly.csv  one row per ZIP per month
    zillow_rent_annual.csv   one row per ZIP per year (for joining to annual
                             Census ACS data)

Usage:
    python 02_data_cleaning/02_clean_zillow.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW, require  # noqa: E402

OUT_DIR = CLEAN
ZILLOW_IN = RAW / "Zip_zori_uc_sfrcondomfr_sm_month.csv"

ID_COLS = ["RegionID", "SizeRank", "RegionName", "RegionType", "StateName",
           "State", "City", "Metro", "CountyName"]

COUNTY_TO_BOROUGH = {
    "New York County": "Manhattan",
    "Kings County": "Brooklyn",
    "Queens County": "Queens",
    "Bronx County": "Bronx",
    "Richmond County": "Staten Island",
}

# Years with fewer observed months than this are flagged in the annual file
MIN_MONTHS_FOR_FULL_YEAR = 12


def load_nyc_wide() -> pd.DataFrame:
    z = pd.read_csv(ZILLOW_IN)
    print(f"[zillow] loaded {len(z):,} ZIPs nationwide x {z.shape[1] - len(ID_COLS)} months")

    z = z[(z["State"] == "NY") & z["CountyName"].isin(COUNTY_TO_BOROUGH)].copy()
    if z["RegionName"].duplicated().any():
        raise ValueError("duplicate ZIP codes in Zillow file")

    # ZIPs are read as integers; store as 5-character strings so they join
    # cleanly with Census ZCTA codes
    z["zip"] = z["RegionName"].astype(str).str.zfill(5)
    z["borough"] = z["CountyName"].map(COUNTY_TO_BOROUGH)
    print(f"[zillow] kept {len(z)} NYC ZIPs: {z['borough'].value_counts().to_dict()}")
    return z


def to_long(z: pd.DataFrame) -> pd.DataFrame:
    month_cols = [c for c in z.columns if c not in ID_COLS + ["zip", "borough"]]
    long = z.melt(id_vars=["zip", "borough"], value_vars=month_cols,
                  var_name="date", value_name="rent")
    long["date"] = pd.to_datetime(long["date"])
    return long.sort_values(["zip", "date"]).reset_index(drop=True)


def fill_internal_gaps(long: pd.DataFrame) -> pd.DataFrame:
    """Linearly interpolate months missing *between* a ZIP's first and last
    observation. Months before a ZIP enters the data are dropped, not filled."""
    # long is sorted by zip, date. A row is inside a ZIP's observed span if
    # there is an observation at or before it AND at or after it.
    obs = long["rent"].notna()
    seen_before = obs.groupby(long["zip"]).cumsum() > 0
    seen_after = obs[::-1].groupby(long["zip"][::-1]).cumsum()[::-1] > 0
    out = long[seen_before & seen_after].copy()

    out["interpolated"] = out["rent"].isna()
    out["rent"] = out.groupby("zip")["rent"].transform(
        lambda s: s.interpolate(method="linear"))
    n_interp = int(out["interpolated"].sum())
    n_zips = out.loc[out["interpolated"], "zip"].nunique()
    print(f"[zillow] interpolated {n_interp} missing months inside {n_zips} ZIP series")
    return out.reset_index(drop=True)


def add_features(long: pd.DataFrame) -> pd.DataFrame:
    long["year"] = long["date"].dt.year
    long["month"] = long["date"].dt.month
    long["year_month"] = long["date"].dt.to_period("M").astype(str)
    long["log_rent"] = np.log(long["rent"])

    g = long.groupby("zip")["rent"]
    long["rent_mom_pct"] = g.pct_change(fill_method=None) * 100
    # Year-over-year change; series have no gaps after interpolation, so a
    # 12-row shift is exactly 12 months
    long["rent_yoy_pct"] = g.pct_change(periods=12, fill_method=None) * 100

    # When each ZIP enters the panel (useful for balanced-panel subsets)
    long["zip_first_month"] = long.groupby("zip")["date"].transform("min")
    return long


def to_annual(long: pd.DataFrame) -> pd.DataFrame:
    annual = (long.groupby(["zip", "borough", "year"])
              .agg(rent_mean=("rent", "mean"),
                   n_months=("rent", "size"),
                   n_interpolated=("interpolated", "sum"))
              .reset_index())
    annual["log_rent_mean"] = np.log(annual["rent_mean"])
    annual["full_year"] = annual["n_months"] >= MIN_MONTHS_FOR_FULL_YEAR
    return annual


def main():
    require(ZILLOW_IN)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    z = load_nyc_wide()
    long = to_long(z)
    long = fill_internal_gaps(long)
    long = add_features(long)

    cols = ["zip", "borough", "date", "year", "month", "year_month", "rent",
            "log_rent", "rent_mom_pct", "rent_yoy_pct", "interpolated",
            "zip_first_month"]
    long = long[cols]
    long.to_csv(OUT_DIR / "zillow_rent_monthly.csv", index=False)

    annual = to_annual(long)
    annual.to_csv(OUT_DIR / "zillow_rent_annual.csv", index=False)

    per_month = long.groupby("date")["zip"].nunique()
    print(f"[zillow] monthly panel: {len(long):,} rows, {long['zip'].nunique()} ZIPs, "
          f"{long['date'].min():%Y-%m} to {long['date'].max():%Y-%m}")
    print(f"[zillow] ZIPs per month: {per_month.iloc[0]} at start -> {per_month.iloc[-1]} at end")
    print(f"[zillow] annual panel: {len(annual):,} rows "
          f"({annual['full_year'].sum():,} with all 12 months)")
    print(f"\nWritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
