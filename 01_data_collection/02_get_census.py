"""
Step 1.2: downloads NYC ZIP code boundaries and Census ACS data by ZIP code.

1. ZIP boundaries: Census 2020 ZCTA (ZIP Code Tabulation Area) cartographic
   boundary file. ZCTAs are the Census's polygon version of ZIP codes. A ZCTA
   is kept if most of its land area is in one of the five NYC counties,
   according to the Census ZCTA-to-county relationship file.
2. ACS 5-year estimates for every NYC ZCTA, one row per ZCTA per year. Needs a
   free Census API key in the CENSUS_API_KEY environment variable
   (sign up at https://api.census.gov/data/key_signup.html). Without one, only
   step 1 runs.

Writes to data/clean/:
    nyc_zcta.geojson     NYC ZCTA polygons (WGS84) with borough
    census_acs_zcta.csv  ACS panel: zip, acs_year, demographic/housing variables

Raw downloads are cached in data/raw/census/ (gitignored).

Usage:
    python 01_data_collection/02_get_census.py
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW  # noqa: E402

OUT_DIR = CLEAN
RAW_DIR = RAW / "census"

ZCTA_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
ZCTA_ZIP = RAW_DIR / "cb_2020_us_zcta520_500k.zip"
REL_URL = ("https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/"
           "tab20_zcta520_county20_natl.txt")
REL_TXT = RAW_DIR / "tab20_zcta520_county20_natl.txt"

NYC_COUNTIES = {
    "36005": "Bronx",
    "36047": "Brooklyn",
    "36061": "Manhattan",
    "36081": "Queens",
    "36085": "Staten Island",
}

ACS_YEARS = range(2015, 2026)  # 5-year ACS end years; unreleased years are skipped

# Raw ACS variables (estimates)
ACS_VARS = {
    "B01003_001E": "population",
    "B01002_001E": "median_age",
    "B19013_001E": "median_household_income",
    "B25064_001E": "median_gross_rent",
    "B25077_001E": "median_home_value",
    "B25002_001E": "housing_units",
    "B25002_003E": "vacant_units",
    "B25003_001E": "occupied_units",
    "B25003_003E": "renter_occupied_units",
    "B15003_001E": "pop_25_plus",
    "B15003_022E": "edu_bachelors",
    "B15003_023E": "edu_masters",
    "B15003_024E": "edu_professional",
    "B15003_025E": "edu_doctorate",
    "B03002_001E": "race_total",
    "B03002_003E": "white_non_hispanic",
    "B03002_004E": "black_non_hispanic",
    "B03002_006E": "asian_non_hispanic",
    "B03002_012E": "hispanic",
}

# ACS top-codes for medians (value Census stores for "X or more")
TOPCODES = {
    "median_household_income": 250_001,
    "median_home_value": 2_000_001,
    "median_gross_rent": 3_501,
}

LOW_POP = 1000  # ZCTAs below this population are flagged low_population


# ---------------------------------------------------------------- boundaries

def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[download] using cached {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def zcta_county() -> pd.DataFrame:
    """Assign each ZCTA to the county holding most of its land area, using the
    official Census ZCTA-to-county relationship file."""
    download(REL_URL, REL_TXT)
    rel = pd.read_csv(REL_TXT, sep="|", dtype=str, encoding="utf-8-sig")
    rel = rel[rel["GEOID_ZCTA5_20"].notna()].copy()
    rel["land_part"] = rel["AREALAND_PART"].astype(float)
    rel["land_total"] = rel["AREALAND_ZCTA5_20"].astype(float)
    top = (rel.sort_values("land_part", ascending=False)
           .drop_duplicates("GEOID_ZCTA5_20"))
    top = top[top["GEOID_COUNTY_20"].isin(NYC_COUNTIES)]
    return pd.DataFrame({
        "zip": top["GEOID_ZCTA5_20"],
        "borough": top["GEOID_COUNTY_20"].map(NYC_COUNTIES),
        # Share of the ZCTA's land in that borough (<100 for ZCTAs that
        # cross a county line, e.g. 11004 Queens/Nassau)
        "pct_land_in_borough": (top["land_part"] / top["land_total"] * 100).round(1),
    })


def nyc_zctas() -> gpd.GeoDataFrame:
    download(ZCTA_URL, ZCTA_ZIP)
    zcta = gpd.read_file(f"zip://{ZCTA_ZIP.resolve()}")
    zcta = zcta.rename(columns={"ZCTA5CE20": "zip"})[["zip", "ALAND20", "geometry"]]

    zcta = zcta.merge(zcta_county(), on="zip", how="inner")
    zcta["land_sq_mi"] = zcta["ALAND20"] / 2_589_988  # sq m -> sq mi

    zcta = zcta[["zip", "borough", "land_sq_mi", "pct_land_in_borough", "geometry"]]
    zcta = zcta.sort_values("zip").to_crs("EPSG:4326").reset_index(drop=True)
    print(f"[zcta] {len(zcta)} NYC ZCTAs: {zcta['borough'].value_counts().to_dict()}")
    return zcta


# ---------------------------------------------------------------- ACS

def fetch_acs_year(year: int, key: str) -> pd.DataFrame | None:
    params = {
        "get": ",".join(ACS_VARS),
        "for": "zip code tabulation area:*",
        "key": key,
    }
    url = f"https://api.census.gov/data/{year}/acs/acs5?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            body = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None  # year not released yet
        raise
    try:
        rows = json.loads(body)
    except json.JSONDecodeError:
        raise RuntimeError(f"Census API returned non-JSON for {year} "
                           f"(is the API key valid?): {body[:200]}")
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df


def clean_acs(raw: pd.DataFrame, year: int, zips: set[str]) -> pd.DataFrame:
    zip_col = [c for c in raw.columns if c.startswith("zip code tabulation area")][0]
    df = raw.rename(columns={zip_col: "zip", **ACS_VARS})
    df = df[df["zip"].isin(zips)].copy()

    num = list(ACS_VARS.values())
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    # Census marks unavailable estimates with large negative codes
    # (e.g. -666666666); treat any negative value as missing
    df[num] = df[num].where(df[num] >= 0)

    def share(a, b):
        return (a / b.replace(0, np.nan)) * 100

    df["acs_year"] = year
    df["pct_renter"] = share(df["renter_occupied_units"], df["occupied_units"])
    df["pct_vacant"] = share(df["vacant_units"], df["housing_units"])
    df["pct_bachelors_plus"] = share(
        df[["edu_bachelors", "edu_masters", "edu_professional", "edu_doctorate"]].sum(axis=1, min_count=4),
        df["pop_25_plus"])
    df["pct_white_nh"] = share(df["white_non_hispanic"], df["race_total"])
    df["pct_black_nh"] = share(df["black_non_hispanic"], df["race_total"])
    df["pct_asian_nh"] = share(df["asian_non_hispanic"], df["race_total"])
    df["pct_hispanic"] = share(df["hispanic"], df["race_total"])

    # ACS caps reported medians (e.g. income "$250,000+" is stored as 250001);
    # flag capped values since the true median is higher
    for col, cap in TOPCODES.items():
        df[f"{col}_topcoded"] = df[col] >= cap

    # ZCTAs that are a single office building, an airport, a park, etc. have
    # almost no residents, and most of their ACS values are missing
    df["low_population"] = df["population"].fillna(0) < LOW_POP

    keep = ["zip", "acs_year", "population", "low_population", "median_age",
            "median_household_income", "median_gross_rent", "median_home_value",
            "housing_units", "occupied_units", "renter_occupied_units",
            "pct_renter", "pct_vacant", "pct_bachelors_plus",
            "pct_white_nh", "pct_black_nh", "pct_asian_nh", "pct_hispanic"]
    keep += [f"{c}_topcoded" for c in TOPCODES]
    return df[keep]


def get_acs(zips: set[str], key: str) -> pd.DataFrame:
    frames = []
    for year in ACS_YEARS:
        raw = fetch_acs_year(year, key)
        if raw is None:
            print(f"[acs] {year}: not available, skipped")
            continue
        df = clean_acs(raw, year, zips)
        print(f"[acs] {year}: {len(df)} NYC ZCTAs")
        frames.append(df)
    acs = pd.concat(frames, ignore_index=True).sort_values(["zip", "acs_year"])
    return acs.reset_index(drop=True)


# ---------------------------------------------------------------- main

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    zcta = nyc_zctas()
    zcta.to_file(OUT_DIR / "nyc_zcta.geojson", driver="GeoJSON")

    # How well do Zillow ZIPs line up with Census ZCTAs?
    zillow_path = OUT_DIR / "zillow_rent_monthly.csv"
    if zillow_path.exists():
        zillow_zips = set(pd.read_csv(zillow_path, dtype={"zip": str}, usecols=["zip"])["zip"])
        missing = sorted(zillow_zips - set(zcta["zip"]))
        print(f"[zcta] Zillow ZIPs with a matching NYC ZCTA: "
              f"{len(zillow_zips) - len(missing)}/{len(zillow_zips)}"
              + (f"; unmatched: {missing}" if missing else ""))

    key = os.environ.get("CENSUS_API_KEY", "").strip()
    if not key:
        print("\n[acs] CENSUS_API_KEY not set; skipping ACS download. "
              "Get a free key at https://api.census.gov/data/key_signup.html")
        return

    acs = get_acs(set(zcta["zip"]), key)
    acs.to_csv(OUT_DIR / "census_acs_zcta.csv", index=False)
    print(f"[acs] {len(acs):,} rows, {acs['zip'].nunique()} ZCTAs, "
          f"years {acs['acs_year'].min()}-{acs['acs_year'].max()}")
    print(f"\nWritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
