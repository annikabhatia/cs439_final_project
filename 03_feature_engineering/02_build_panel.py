"""
Builds the analysis panel for the rent analysis.

1. Airbnb concentration per housing unit, per ZIP and snapshot:
       entire-home listings / ACS housing units * 1,000
   2019 snapshot uses ACS 2019 housing units; 2026 uses the latest ACS year
   (2024).
2. ZIP x month rent panel: Zillow rent + Airbnb concentration + ACS controls
   + Local Law 18 timing. Covers every month Zillow has; rent_analysis.py
   applies the 2022-onward filter.

Step 3.2. Inputs (made by steps 2.2, 1.2 and 3.1):
    data/clean/zillow_rent_monthly.csv
    data/clean/census_acs_zcta.csv
    data/clean/airbnb_zip_snapshots.csv

Writes to data/clean/:
    airbnb_concentration.csv  zip x snapshot_year concentration measures
    rent_panel.csv            zip x month panel

Usage:
    python 03_feature_engineering/02_build_panel.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, require  # noqa: E402

# NYC Local Law 18 enforcement began 5 Sept 2023. Zillow dates are month-end,
# so the first treated month is Sept 2023.
LAW_MONTH = pd.Timestamp("2023-09-30")

SNAPSHOT_ACS_YEAR = {2019: 2019, 2026: None}  # None = latest available ACS


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(CLEAN / name, dtype={"zip": str}, **kw)


def concentration(acs: pd.DataFrame) -> pd.DataFrame:
    snap = read("airbnb_zip_snapshots.csv")
    latest = int(acs["acs_year"].max())

    target = snap["snapshot_year"].map(lambda y: SNAPSHOT_ACS_YEAR[y] or latest)

    # Use the target ACS year; if a ZIP has no row that year (e.g. 11249,
    # created in 2020, has no 2019 ACS), use its nearest available year
    units = acs[["zip", "acs_year", "housing_units", "low_population"]]
    cand = snap[["zip", "snapshot_year"]].assign(target=target).merge(units, on="zip")
    cand["dist"] = (cand["acs_year"] - cand["target"]).abs()
    best = (cand.sort_values(["dist", "acs_year"])
            .drop_duplicates(["zip", "snapshot_year"])
            .drop(columns=["target", "dist"]))
    c = snap.merge(best, on=["zip", "snapshot_year"], how="left")
    fallback = c[c["acs_year"] != target.values]
    if len(fallback):
        print(f"[concentration] nearest-year ACS used for: "
              + ", ".join(f"{z} ({s} -> ACS {a})" for z, s, a in
                          fallback[["zip", "snapshot_year", "acs_year"]].itertuples(index=False)))

    per_1k = 1000 / c["housing_units"].where(c["housing_units"] > 0)
    c["entire_home_per_1k_units"] = c["n_entire_home"] * per_1k
    c["listings_per_1k_units"] = c["n_listings"] * per_1k
    c["short_term_per_1k_units"] = c["n_short_term"] * per_1k
    # Ratios for near-empty ZIPs (office towers, airports) are meaningless
    ratio_cols = [col for col in c if col.endswith("_per_1k_units")]
    # (ZIPs with no ACS row for that year, e.g. 11249 before 2021, count as
    # missing too)
    no_ratio = c["low_population"].isna() | c["low_population"].eq(True)
    c.loc[no_ratio, ratio_cols] = np.nan

    cols = ["zip", "borough", "snapshot_year", "acs_year", "housing_units",
            "low_population", "n_listings", "n_entire_home", "n_short_term",
            *ratio_cols]
    c = c[cols].sort_values(["zip", "snapshot_year"]).reset_index(drop=True)

    s = c.groupby("snapshot_year")["entire_home_per_1k_units"].describe()
    print("[concentration] entire-home listings per 1,000 housing units:\n"
          + s[["count", "mean", "50%", "max"]].round(1).to_string())
    return c


def acs_controls(acs: pd.DataFrame) -> pd.DataFrame:
    a = acs[["zip", "acs_year", "population", "median_household_income",
             "pct_bachelors_plus", "pct_renter", "pct_vacant"]].copy()
    a["log_population"] = np.log(a["population"].where(a["population"] > 0))
    a["log_median_income"] = np.log(a["median_household_income"])
    return a.drop(columns=["population", "median_household_income"])


def seasonally_adjust(rent: pd.DataFrame) -> pd.Series:
    """ZIP-specific seasonal adjustment of log rent (classical decomposition).
    Zillow's ZORI is not seasonally adjusted. For each ZIP: detrend with a
    centred 2x12 moving average, average the deviations by calendar month
    (over the ZIP's full history), and subtract that seasonal profile."""
    def per_zip(g):
        ma = g["log_rent"].rolling(12, center=True).mean().rolling(2).mean().shift(-1)
        dev = g["log_rent"] - ma
        month = g["date"].dt.month
        profile = dev.groupby(month).mean()
        profile = profile - profile.mean()
        return g["log_rent"] - month.map(profile).fillna(0)

    rent = rent.sort_values(["zip", "date"])
    return rent.groupby("zip", group_keys=False)[["date", "log_rent"]].apply(per_zip)


def rent_panel(conc: pd.DataFrame, acs: pd.DataFrame) -> pd.DataFrame:
    rent = read("zillow_rent_monthly.csv", parse_dates=["date"])
    p = rent[["zip", "borough", "date", "year", "year_month", "rent",
              "log_rent", "interpolated"]].copy()
    p["log_rent_sa"] = seasonally_adjust(p)

    wide = conc.pivot(index="zip", columns="snapshot_year",
                      values="entire_home_per_1k_units")
    p["conc_pre"] = p["zip"].map(wide[2019])    # before Local Law 18
    p["conc_post"] = p["zip"].map(wide[2026])   # after Local Law 18

    p["post"] = (p["date"] >= LAW_MONTH).astype(int)
    # Time-varying concentration: the 2019 snapshot stands for the pre-law
    # period, the 2026 snapshot for the post-law period
    p["conc"] = np.where(p["post"] == 1, p["conc_post"], p["conc_pre"])
    p["months_from_law"] = ((p["date"].dt.year - LAW_MONTH.year) * 12
                            + p["date"].dt.month - LAW_MONTH.month)

    # 5-year ACS matched on end year = calendar year; months after the latest
    # release reuse the latest year
    latest = int(acs["acs_year"].max())
    p["acs_year"] = p["year"].clip(upper=latest)
    p = p.merge(acs_controls(acs), on=["zip", "acs_year"], how="left")

    p = p.sort_values(["zip", "date"]).reset_index(drop=True)
    print(f"[panel] {len(p):,} ZIP-months, {p['zip'].nunique()} ZIPs, "
          f"{p['date'].min():%Y-%m} to {p['date'].max():%Y-%m}; "
          f"concentration missing for {p.loc[p['conc_pre'].isna(), 'zip'].nunique()} ZIPs")
    return p


def main():
    require(*(CLEAN / f for f in ("zillow_rent_monthly.csv", "census_acs_zcta.csv",
                                  "airbnb_zip_snapshots.csv")))
    acs = read("census_acs_zcta.csv")
    conc = concentration(acs)
    conc.to_csv(CLEAN / "airbnb_concentration.csv", index=False)

    panel = rent_panel(conc, acs)
    panel.to_csv(CLEAN / "rent_panel.csv", index=False)
    print(f"\nWritten to {CLEAN}")


if __name__ == "__main__":
    main()
