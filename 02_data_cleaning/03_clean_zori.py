"""
Step 2.3 (optional; nothing downstream uses its output): data cleaning for
the Zillow Observed Rent Index (ZIP, smoothed, all homes
plus multifamily):

    https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv

Downloads the raw wide file to data/raw/ if step 1.1 has not already,
keeps the five NYC boroughs, and writes a tidy monthly panel to
data/clean/zori_clean.csv.

Usage:
    python 02_data_cleaning/03_clean_zori.py
"""

import sys
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW  # noqa: E402

DATA_DIR = RAW
OUT_DIR = CLEAN

ZORI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zori/"
    "Zip_zori_uc_sfrcondomfr_sm_month.csv"
)
# same file 01_data_collection/01_download_raw_data.py downloads
ZORI_IN = DATA_DIR / "Zip_zori_uc_sfrcondomfr_sm_month.csv"

#county names are not unique across states, so the state filter is required
NYC_COUNTIES = {
    "New York County": "Manhattan",
    "Kings County": "Brooklyn",
    "Queens County": "Queens",
    "Bronx County": "Bronx",
    "Richmond County": "Staten Island",
}

ID_COLS = [
    "RegionID", "SizeRank", "RegionName", "RegionType",
    "StateName", "State", "City", "Metro", "CountyName",
]


def ensure_raw() -> None:
    if ZORI_IN.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[zori] downloading {ZORI_URL}")
    urlretrieve(ZORI_URL, ZORI_IN)


def clean_zori() -> pd.DataFrame:
    df = pd.read_csv(ZORI_IN, dtype={"RegionName": "string"})
    n0 = len(df)
    print(f"[zori] loaded {n0:,} rows x {df.shape[1]} cols")

    df = df[(df["State"] == "NY") & (df["CountyName"].isin(NYC_COUNTIES))]
    print(f"[zori] NYC ZIPs: {len(df):,}")

    date_cols = [c for c in df.columns if c not in ID_COLS]
    long = df.melt(
        id_vars=["RegionID", "SizeRank", "RegionName", "CountyName"],
        value_vars=date_cols,
        var_name="date",
        value_name="zori",
    )
    n_long = len(long)

    long = long.rename(columns={
        "RegionID": "region_id",
        "SizeRank": "size_rank",
        "RegionName": "zip",
        "CountyName": "borough",
    })
    long["borough"] = long["borough"].map(NYC_COUNTIES)
    long["zip"] = long["zip"].str.zfill(5)
    long["date"] = pd.to_datetime(long["date"], errors="coerce")
    long["zori"] = pd.to_numeric(long["zori"], errors="coerce")

    long.loc[long["zori"] <= 0, "zori"] = pd.NA
    missing = long["zori"].isna() | long["date"].isna()
    long = long[~missing]

    p_hi = long["zori"].quantile(0.995)
    long["zori_outlier"] = long["zori"] > p_hi

    long = long.drop_duplicates(subset=["region_id", "date"])
    long = long.sort_values(["borough", "zip", "date"]).reset_index(drop=True)

    print(f"[zori] dropped {n_long - len(long):,} month-rows with missing rent; "
          f"{len(long):,} remain")
    print(f"[zori] {long['zip'].nunique()} ZIPs, "
          f"{long['date'].min():%Y-%m} to {long['date'].max():%Y-%m}")
    print(f"[zori] outlier threshold: ${p_hi:,.2f} "
          f"({int(long['zori_outlier'].sum())} flagged)")
    return long


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_raw()
    zori = clean_zori()
    zori.to_csv(OUT_DIR / "zori_clean.csv", index=False)
    print(f"\nCleaned file written to {OUT_DIR / 'zori_clean.csv'}")


if __name__ == "__main__":
    main()
