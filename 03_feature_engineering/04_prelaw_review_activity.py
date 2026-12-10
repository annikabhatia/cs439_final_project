"""
Step 3.4: a pre-law Airbnb measure closer to the law than the 2019 snapshot.

For each ZIP: entire-home Airbnb reviews per 1,000 housing units over the 12
months before Local Law 18 (Sept 2022 - Aug 2023). Used by the rent analysis
as a robustness check on the 2019 baseline, which is four years before the law
and pre-COVID.

LIMITATION (read before using). Reviews come from the 2026 Inside Airbnb
scrape, which only contains listings still listed in 2026. Listings removed
by Local Law 18 (and their reviews) are missing, so this measure undercounts
pre-law activity most where the law removed the most listings. The script
tests how much this matters on 2019, the one year where the full snapshot is
available: survivor-only 2019 reviews vs. the true 2019 review rate.

Inputs (made by steps 1.2, 2.1 and 3.1):
    data/clean/reviews_clean.csv, data/clean/listings_clean.csv
    data/clean/airbnb_listing_zip.csv, data/clean/census_acs_zcta.csv
    data/clean/airbnb_concentration.csv, data/raw/AB_NYC_2019.csv
Writes:
    data/clean/airbnb_zip_prelaw_reviews.csv   one row per ZIP
    results/review_measure_validation.csv      the 2019 validation numbers

Usage:
    python 03_feature_engineering/04_prelaw_review_activity.py
"""

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW, RESULTS, require  # noqa: E402

ENTIRE = "Entire home/apt"
WINDOW = (pd.Timestamp("2022-09-01"), pd.Timestamp("2023-08-31"))  # 12 months pre-law
ACS_TARGET = 2023                                                  # ACS year for units
# 2019 validation: listings with a review in the 12 months before the July 2019 scrape
SNAP_2019 = pd.Timestamp("2019-07-08")

INPUTS = [CLEAN / "reviews_clean.csv", CLEAN / "listings_clean.csv",
          CLEAN / "airbnb_listing_zip.csv", CLEAN / "census_acs_zcta.csv",
          CLEAN / "airbnb_concentration.csv", RAW / "AB_NYC_2019.csv"]


def survivor_reviews() -> pd.DataFrame:
    """Entire-home reviews of listings in the 2026 scrape, mapped to ZIP."""
    m = pd.read_csv(CLEAN / "airbnb_listing_zip.csv", dtype={"zip": str})
    zip_2026 = m[m["snapshot_year"] == 2026].dropna(subset=["zip"]).set_index("id")["zip"]
    room = pd.read_csv(CLEAN / "listings_clean.csv",
                       usecols=["id", "room_type"]).set_index("id")["room_type"]
    r = pd.read_csv(CLEAN / "reviews_clean.csv", usecols=["listing_id", "date"],
                    parse_dates=["date"])
    r = r[r["listing_id"].map(room).eq(ENTIRE)].copy()
    r["zip"] = r["listing_id"].map(zip_2026)
    return r.dropna(subset=["zip"])


def housing_units() -> pd.DataFrame:
    """Housing units per ZIP from the ACS year nearest ACS_TARGET."""
    acs = pd.read_csv(CLEAN / "census_acs_zcta.csv", dtype={"zip": str},
                      usecols=["zip", "acs_year", "housing_units", "low_population"])
    acs["dist"] = (acs["acs_year"] - ACS_TARGET).abs()
    return (acs.sort_values(["dist", "acs_year"]).drop_duplicates("zip")
               .drop(columns="dist").set_index("zip"))


def prelaw_measure(r: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    w = r[r["date"].between(*WINDOW)]
    g = w.groupby("zip")
    out = units.copy()
    out["n_reviews_entire_home"] = g.size().reindex(out.index, fill_value=0)
    out["n_listings_reviewed"] = g["listing_id"].nunique().reindex(out.index, fill_value=0)
    ok = (out["housing_units"] > 0) & ~out["low_population"].fillna(True).astype(bool)
    out["reviews_per_1k_units"] = (out["n_reviews_entire_home"] * 1000
                                   / out["housing_units"]).where(ok)
    out.insert(0, "window", f"{WINDOW[0]:%Y-%m}_to_{WINDOW[1]:%Y-%m}")
    return out.reset_index()


def validate_2019(r: pd.DataFrame, prelaw: pd.DataFrame) -> pd.DataFrame:
    """How well do survivor-only reviews track the full 2019 snapshot?"""
    conc = pd.read_csv(CLEAN / "airbnb_concentration.csv", dtype={"zip": str})
    c19 = conc[conc["snapshot_year"] == 2019].set_index("zip")
    c26 = conc[conc["snapshot_year"] == 2026].set_index("zip")
    units19 = c19["housing_units"]

    # Truth: the full July 2019 snapshot. Annual review rate of entire homes
    # reviewed in the year before the scrape = reviews_per_month x 12.
    ab = pd.read_csv(RAW / "AB_NYC_2019.csv", parse_dates=["last_review"])
    m = pd.read_csv(CLEAN / "airbnb_listing_zip.csv", dtype={"zip": str})
    ab = ab.merge(m[m["snapshot_year"] == 2019], on="id")
    act = ab[(ab["room_type"] == ENTIRE)
             & (ab["last_review"] >= SNAP_2019 - pd.DateOffset(years=1))]
    true19 = act.groupby("zip")["reviews_per_month"].sum() * 12

    surv19 = r[r["date"].between(SNAP_2019 - pd.DateOffset(years=1), SNAP_2019)]
    surv19 = surv19.groupby("zip").size()

    d = pd.DataFrame({"conc_2019": c19["entire_home_per_1k_units"],
                      "conc_2026": c26["entire_home_per_1k_units"]}).dropna()
    d["true_reviews_2019"] = true19.reindex(d.index, fill_value=0) / units19 * 1000
    d["survivor_reviews_2019"] = surv19.reindex(d.index, fill_value=0) / units19 * 1000
    d["survivor_reviews_prelaw"] = prelaw.set_index("zip")["reviews_per_1k_units"]
    d = d.dropna()

    pairs = [
        ("survivor_reviews_2019", "true_reviews_2019",
         "Survivor-only vs true review rate, 2019 (does the method work?)"),
        ("survivor_reviews_2019", "conc_2019", "Survivor-only 2019 reviews vs 2019 concentration"),
        ("true_reviews_2019", "conc_2019", "True 2019 reviews vs 2019 concentration (benchmark)"),
        ("survivor_reviews_prelaw", "conc_2019", "Pre-law measure vs 2019 concentration"),
        ("survivor_reviews_prelaw", "conc_2026", "Pre-law measure vs 2026 concentration"),
    ]
    rows = [{"comparison": label, "x": a, "y": b, "n_zips": len(d),
             "pearson": stats.pearsonr(d[a], d[b])[0],
             "spearman": stats.spearmanr(d[a], d[b])[0]} for a, b, label in pairs]
    capture = surv19.sum() / true19.sum()
    rows.append({"comparison": "Share of true 2019 review activity captured by survivors",
                 "x": "survivor_reviews_2019", "y": "true_reviews_2019",
                 "n_zips": len(d), "pearson": None, "spearman": None, "share": capture})
    return pd.DataFrame(rows)


def main():
    require(*INPUTS)
    RESULTS.mkdir(exist_ok=True)

    r = survivor_reviews()
    prelaw = prelaw_measure(r, housing_units())
    prelaw.to_csv(CLEAN / "airbnb_zip_prelaw_reviews.csv", index=False)

    v = validate_2019(r, prelaw)
    v.to_csv(RESULTS / "review_measure_validation.csv", index=False)

    ok = prelaw["reviews_per_1k_units"].dropna()
    print(f"[prelaw] {WINDOW[0]:%b %Y} - {WINDOW[1]:%b %Y}: "
          f"{int(prelaw['n_reviews_entire_home'].sum()):,} entire-home reviews; "
          f"{len(ok)} ZIPs with a ratio (mean {ok.mean():.1f}, SD {ok.std():.1f} "
          f"reviews per 1,000 units)")
    print("[validation] correlations across ZIPs (Pearson / Spearman):")
    for _, row in v.iterrows():
        if pd.notna(row["pearson"]):
            print(f"  {row['comparison']:<66} {row['pearson']:.2f} / {row['spearman']:.2f}")
        else:
            print(f"  {row['comparison']:<66} {row['share']:.0%}")
    print(f"\nWritten: {CLEAN / 'airbnb_zip_prelaw_reviews.csv'}, "
          f"{RESULTS / 'review_measure_validation.csv'}")


if __name__ == "__main__":
    main()
