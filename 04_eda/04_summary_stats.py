"""
Step 4.4 (EDA): summary statistics by borough for the rent analysis: rent,
Airbnb concentration and the Census (ACS) controls.

Unit: one row per ZIP. Sample: ZIPs with Zillow rent in Aug 2023 (the month
before Local Law 18) and in the latest month, and a 2019 concentration value
(the same 113 ZIPs as 03_concentration_vs_rent_change.py). Rent and Census
values are each ZIP's Aug 2023 row of the panel (ACS 5-year estimate matched
to that month). Cells are mean (SD); medians are across ZIPs, not people.

Inputs (made by steps 3.2 and 1.2):
    data/clean/rent_panel.csv
    data/clean/census_acs_zcta.csv   (only for the income top-coding flag)
Writes: results/summary_stats_by_borough.csv  (tidy: variable x borough)
        results/summary_stats_by_borough.md   (formatted table for the report)

Usage:
    python 04_eda/04_summary_stats.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RESULTS, require  # noqa: E402

PANEL = CLEAN / "rent_panel.csv"
ACS = CLEAN / "census_acs_zcta.csv"
BASE_MONTH = pd.Timestamp("2023-08-31")
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

# (column, label, format for mean and SD)
VARIABLES = [
    ("rent", "Monthly rent, Aug 2023 ($)", "{:,.0f}"),
    ("rent_change", "Rent change, Aug 2023 to {end} (%)", "{:.1f}"),
    ("conc_pre", "Entire-home Airbnb per 1,000 units, 2019", "{:.1f}"),
    ("conc_post", "Entire-home Airbnb per 1,000 units, 2026", "{:.1f}"),
    ("median_income", "Median household income ($)", "{:,.0f}"),
    ("pct_bachelors_plus", "Bachelor's degree or higher (%)", "{:.1f}"),
    ("pct_renter", "Renter-occupied homes (%)", "{:.1f}"),
    ("population", "Population", "{:,.0f}"),
]


def build() -> tuple[pd.DataFrame, pd.Timestamp]:
    p = pd.read_csv(PANEL, dtype={"zip": str}, parse_dates=["date"])
    end = p["date"].max()
    base = p[p["date"] == BASE_MONTH].set_index("zip")
    last = p[p["date"] == end].set_index("zip")["rent"]

    z = base[["borough", "acs_year", "rent", "conc_pre", "conc_post",
              "pct_bachelors_plus", "pct_renter"]].copy()
    z["rent_change"] = (last / z["rent"] - 1) * 100
    z["median_income"] = np.exp(base["log_median_income"])
    z["population"] = np.exp(base["log_population"])
    z = z.dropna(subset=["rent", "rent_change", "conc_pre"]).reset_index()

    acs = pd.read_csv(ACS, dtype={"zip": str},
                      usecols=["zip", "acs_year", "median_household_income_topcoded"])
    z = z.merge(acs, on=["zip", "acs_year"], how="left")
    return z, end


def summarize(z: pd.DataFrame) -> pd.DataFrame:
    groups = [(b, z[z["borough"] == b]) for b in BOROUGHS] + [("All NYC", z)]
    rows = []
    for name, g in groups:
        for col, _, _ in VARIABLES:
            v = g[col].dropna()
            rows.append({"variable": col, "borough": name, "mean": v.mean(),
                         "sd": v.std(), "n_zips": len(v)})
    return pd.DataFrame(rows)


def markdown(stats: pd.DataFrame, z: pd.DataFrame, end: pd.Timestamp) -> str:
    cols = BOROUGHS + ["All NYC"]
    n = stats[stats["variable"] == "rent"].set_index("borough")["n_zips"]
    lines = ["| | " + " | ".join(cols) + " |",
             "|---|" + "---:|" * len(cols),
             "| ZIP codes | " + " | ".join(str(int(n[c])) for c in cols) + " |"]
    s = stats.set_index(["variable", "borough"])
    for col, label, fmt in VARIABLES:
        cells = []
        for c in cols:
            r = s.loc[(col, c)]
            cells.append("–" if r["n_zips"] == 0 else
                         f"{fmt.format(r['mean'])} ({fmt.format(r['sd'])})")
        lines.append(f"| {label.format(end=f'{end:%b %Y}')} | " + " | ".join(cells) + " |")
    years = sorted(z["acs_year"].astype(int).unique())
    acs = f"ACS {years[0]}" if len(years) == 1 else f"ACS {years[0]}–{years[-1]}"
    top = z[z["median_household_income_topcoded"].eq(True)]
    note = (f"Mean (SD) across ZIP codes. Rent: Zillow Observed Rent Index. Census "
            f"variables: {acs} 5-year estimates. Concentration: Inside Airbnb "
            f"snapshots (July 2019, Sept 2026).")
    if len(top):
        note += (f" Median income is top-coded at $250,001 for {len(top)} ZIP(s) "
                 f"({', '.join(top['zip'])}), so means for "
                 f"{', '.join(sorted(top['borough'].unique()))} and All NYC are "
                 f"slightly understated.")
    lines += ["", note]
    return "\n".join(lines) + "\n"


def main():
    require(PANEL, ACS)
    RESULTS.mkdir(exist_ok=True)
    z, end = build()
    stats = summarize(z)
    stats.to_csv(RESULTS / "summary_stats_by_borough.csv", index=False)
    table = markdown(stats, z, end)
    (RESULTS / "summary_stats_by_borough.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Written: {RESULTS / 'summary_stats_by_borough.csv'}, "
          f"{RESULTS / 'summary_stats_by_borough.md'}")


if __name__ == "__main__":
    main()
