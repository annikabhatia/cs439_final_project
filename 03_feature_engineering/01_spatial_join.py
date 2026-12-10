"""
Spatial join: assigns Airbnb listings to NYC ZIP codes (Census ZCTAs) and
aggregates Airbnb activity per ZIP.

Step 3.1. Inputs (made by steps 1.2 and 2.1):
    data/clean/nyc_zcta.geojson
    data/clean/listings_clean.csv   Inside Airbnb snapshot, Sept 2026
    data/raw/AB_NYC_2019.csv        Inside Airbnb snapshot, July 2019
    data/clean/reviews_clean.csv

Writes to data/clean/:
    airbnb_listing_zip.csv      listing id -> zip, for both snapshots
    airbnb_zip_snapshots.csv    one row per ZIP per snapshot (2019, 2026):
                                listing counts by type, prices, activity
    airbnb_zip_reviews_year.csv one row per ZIP per year: review counts.
                                CAUTION: reviews exist only for listings still
                                listed in 2026, so earlier years undercount
                                (only ~15% of 2019 listings survive to 2026).
                                Use as a rough activity proxy, not a census.

Usage:
    python 03_feature_engineering/01_spatial_join.py
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW, require  # noqa: E402

NYC_CRS = "EPSG:2263"      # NY State Plane (feet), for distances
MAX_SNAP_FT = 650          # ~200 m: snap points just outside any ZCTA (shoreline)

ENTIRE = "Entire home/apt"
PRIVATE = "Private room"


# ---------------------------------------------------------------- join

def assign_zip(df: pd.DataFrame, zcta: gpd.GeoDataFrame, label: str) -> pd.Series:
    """Return the ZCTA containing each listing's coordinates. Listings just
    outside every polygon (piers, shoreline generalisation) are snapped to the
    nearest ZCTA within MAX_SNAP_FT; anything farther stays missing."""
    pts = gpd.GeoDataFrame(
        index=df.index,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    ).to_crs(NYC_CRS)
    zp = zcta[["zip", "geometry"]].to_crs(NYC_CRS)

    inside = gpd.sjoin(pts, zp, how="left", predicate="within")
    inside = inside[~inside.index.duplicated()]  # a point on a shared border
    zip_ = inside["zip"].copy()

    missing = zip_.isna()
    n_snapped = 0
    if missing.any():
        near = gpd.sjoin_nearest(pts[missing], zp, how="left",
                                 max_distance=MAX_SNAP_FT)
        near = near[~near.index.duplicated()]
        zip_.loc[near.index] = near["zip"]
        n_snapped = int(near["zip"].notna().sum())

    n_out = int(zip_.isna().sum())
    print(f"[join] {label}: {len(df):,} listings, {len(df) - n_out - n_snapped:,} inside a ZCTA, "
          f"{n_snapped} snapped to nearest, {n_out} unassigned")
    return zip_


# ---------------------------------------------------------------- snapshots

def load_2026() -> pd.DataFrame:
    cols = ["id", "latitude", "longitude", "room_type", "price", "minimum_nights",
            "number_of_reviews_ltm", "calculated_host_listings_count",
            "license_status", "estimated_occupancy_l365d"]
    l = pd.read_csv(CLEAN / "listings_clean.csv", usecols=cols)
    l["active"] = l["number_of_reviews_ltm"] > 0
    l["snapshot_year"] = 2026
    return l


def load_2019() -> pd.DataFrame:
    l = pd.read_csv(RAW / "AB_NYC_2019.csv")
    l = l.drop_duplicates("id")
    l.loc[l["price"] <= 0, "price"] = np.nan
    # Active = reviewed within the 12 months before the scrape (last review
    # in the file is 2019-07-08)
    last = pd.to_datetime(l["last_review"], errors="coerce")
    l["active"] = last >= last.max() - pd.DateOffset(years=1)
    l["snapshot_year"] = 2019
    return l


def summarise(l: pd.DataFrame) -> pd.DataFrame:
    l = l.assign(
        is_entire=l["room_type"].eq(ENTIRE),
        is_private=l["room_type"].eq(PRIVATE),
        # NYC Local Law 18 (Sept 2023) effectively bans most stays < 30 nights
        is_short_term=l["minimum_nights"] < 30,
        is_multi_host=l["calculated_host_listings_count"] > 1,
    )
    g = l.groupby("zip")
    out = pd.DataFrame({
        "n_listings": g.size(),
        "n_entire_home": g["is_entire"].sum(),
        "n_private_room": g["is_private"].sum(),
        "n_short_term": g["is_short_term"].sum(),
        "n_active": g["active"].sum(),
        "n_multi_listing_host": g["is_multi_host"].sum(),
        "median_price": g["price"].median(),
        "median_price_entire_home": l[l["is_entire"]].groupby("zip")["price"].median(),
    })
    return out


def snapshots(zcta: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, mapping = [], []
    for l in (load_2019(), load_2026()):
        year = int(l["snapshot_year"].iloc[0])
        l["zip"] = assign_zip(l, zcta, f"{year} snapshot")
        mapping.append(l[["id", "snapshot_year", "zip"]])

        s = summarise(l.dropna(subset=["zip"]))
        # Every NYC ZCTA gets a row; ZIPs with no listings get zeros
        s = s.reindex(zcta["zip"])
        count_cols = [c for c in s.columns if c.startswith("n_")]
        s[count_cols] = s[count_cols].fillna(0).astype(int)
        s.index.name = "zip"
        s = s.reset_index()
        s.insert(1, "snapshot_year", year)
        frames.append(s)

    snap = pd.concat(frames, ignore_index=True)
    snap["pct_entire_home"] = (snap["n_entire_home"] / snap["n_listings"].replace(0, np.nan) * 100)
    snap = snap.merge(zcta[["zip", "borough", "land_sq_mi"]], on="zip", how="left")
    snap["listings_per_sq_mi"] = snap["n_listings"] / snap["land_sq_mi"]
    snap = snap.drop(columns="land_sq_mi").sort_values(["zip", "snapshot_year"])
    return snap.reset_index(drop=True), pd.concat(mapping, ignore_index=True)


# ---------------------------------------------------------------- reviews

def reviews_by_year(mapping: pd.DataFrame, zcta: gpd.GeoDataFrame) -> pd.DataFrame:
    zip_2026 = (mapping[mapping["snapshot_year"] == 2026]
                .dropna(subset=["zip"]).set_index("id")["zip"])
    room = pd.read_csv(CLEAN / "listings_clean.csv", usecols=["id", "room_type"]).set_index("id")["room_type"]

    r = pd.read_csv(CLEAN / "reviews_clean.csv", usecols=["listing_id", "date"],
                    parse_dates=["date"])
    r["zip"] = r["listing_id"].map(zip_2026)
    r["year"] = r["date"].dt.year
    r["is_entire"] = r["listing_id"].map(room).eq(ENTIRE)
    r = r.dropna(subset=["zip"])

    g = r.groupby(["zip", "year"])
    out = pd.DataFrame({
        "n_reviews": g.size(),
        "n_reviews_entire_home": g["is_entire"].sum(),
        "n_listings_reviewed": g["listing_id"].nunique(),
    })

    # Full ZIP x year grid so ZIP-years with no reviews are 0, not missing
    years = range(int(r["year"].min()), int(r["year"].max()) + 1)
    idx = pd.MultiIndex.from_product([zcta["zip"], years], names=["zip", "year"])
    out = out.reindex(idx, fill_value=0).reset_index()

    last_date = r["date"].max()
    out["partial_year"] = out["year"] == last_date.year  # scrape ended mid-year
    print(f"[reviews] {len(r):,} reviews over {out['zip'].nunique()} ZIPs, "
          f"{years.start}-{years.stop - 1} (last review {last_date:%Y-%m-%d}; "
          f"{last_date.year} is a partial year)")
    return out


# ---------------------------------------------------------------- main

def main():
    require(CLEAN / "nyc_zcta.geojson", CLEAN / "listings_clean.csv",
            RAW / "AB_NYC_2019.csv", CLEAN / "reviews_clean.csv")
    zcta = gpd.read_file(CLEAN / "nyc_zcta.geojson")

    snap, mapping = snapshots(zcta)
    mapping.to_csv(CLEAN / "airbnb_listing_zip.csv", index=False)
    snap.to_csv(CLEAN / "airbnb_zip_snapshots.csv", index=False)

    tot = snap.groupby("snapshot_year")[["n_listings", "n_entire_home", "n_short_term", "n_active"]].sum()
    print("[snapshots] NYC totals:\n" + tot.to_string())

    rev = reviews_by_year(mapping, zcta)
    rev.to_csv(CLEAN / "airbnb_zip_reviews_year.csv", index=False)

    print(f"\nWritten to {CLEAN}")


if __name__ == "__main__":
    main()
