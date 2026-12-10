"""
Step 1.1: download the raw data into data/raw/.

    listings.csv, reviews.csv, neighbourhoods.geojson
        Inside Airbnb, New York City, scrape of 2026-09-14
    Zip_zori_uc_sfrcondomfr_sm_month.csv
        Zillow Observed Rent Index (ZORI), ZIP level, smoothed
    AB_NYC_2019.csv
        Inside Airbnb July 2019 snapshot. Kaggle requires a login, so this one
        is a manual download: "New York City Airbnb Open Data" on Kaggle.

Files that already exist are skipped. Census data and ZIP boundaries are
downloaded in the next step (02_get_census.py).

Usage:
    python 01_data_collection/01_download_raw_data.py
"""

import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import RAW  # noqa: E402

AIRBNB = "https://data.insideairbnb.com/united-states/ny/new-york-city/2026-09-14"

DOWNLOADS = {
    # file in data/raw     : (url, gzipped?)
    "listings.csv": (f"{AIRBNB}/data/listings.csv.gz", True),
    "reviews.csv": (f"{AIRBNB}/data/reviews.csv.gz", True),
    "neighbourhoods.geojson": (f"{AIRBNB}/visualisations/neighbourhoods.geojson", False),
    "Zip_zori_uc_sfrcondomfr_sm_month.csv": (
        "https://files.zillowstatic.com/research/public_csvs/zori/"
        "Zip_zori_uc_sfrcondomfr_sm_month.csv", False),
}


def download(name: str, url: str, gzipped: bool) -> None:
    dest = RAW / name
    if dest.exists():
        print(f"[download] {name}: already present, skipped")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {name} <- {url}")
    urllib.request.urlretrieve(url, tmp)
    if gzipped:
        with gzip.open(tmp, "rb") as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
        tmp.unlink()
    else:
        tmp.replace(dest)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, gz) in DOWNLOADS.items():
        download(name, url, gz)

    if not (RAW / "AB_NYC_2019.csv").exists():
        print("\n[download] AB_NYC_2019.csv is missing. Download it manually from Kaggle\n"
              "  ('New York City Airbnb Open Data') and put it in data/raw/.\n"
              "  It is needed from step 3 (feature engineering) onward.")
    print(f"\nRaw data in {RAW}")


if __name__ == "__main__":
    main()
