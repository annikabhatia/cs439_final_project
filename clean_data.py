"""
Data cleaning for the Inside Airbnb NYC files:
    data/listings.csv, data/reviews.csv, data/neighbourhoods.geojson

Writes cleaned outputs to data/clean/:
    listings_clean.csv, reviews_clean.csv, neighbourhoods_clean.geojson

Usage:
    python clean_data.py
"""

import html
import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = DATA_DIR / "clean"

LISTINGS_IN = DATA_DIR / "listings.csv"
REVIEWS_IN = DATA_DIR / "reviews.csv"
GEOJSON_IN = DATA_DIR / "neighbourhoods.geojson"

#the rough NYC bounding box, used to catch bad coordinates
NYC_LAT = (40.45, 40.95)
NYC_LON = (-74.30, -73.65)

#columns with no analytical value (URLs, raw JSON, IDs duplicated elsewhere)
LISTINGS_DROP = [
    "listing_url", "scrape_id", "picture_url", "host_url", "host_profile_url",
    "host_picture_url", "price_quote_raw",
    "price_quote_price_per_night",  # identical to price
]

BOOL_COLS = [
    "host_is_superhost", "host_has_profile_pic", "host_identity_verified",
    "has_availability",
]

DATE_COLS = [
    "last_scraped", "calendar_last_scraped", "first_review", "last_review",
    "price_quote_checkin_date", "price_quote_checkout_date",
]

TEXT_COLS = ["name", "description", "host_name", "host_about", "host_location"]


_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_text(s: pd.Series) -> pd.Series:
    """Replace <br> with spaces, strip other HTML tags/entities, collapse whitespace."""
    s = s.astype("string")
    s = s.str.replace(_BR_RE, " ", regex=True)
    s = s.str.replace(_TAG_RE, "", regex=True)
    s = s.map(lambda x: html.unescape(x) if isinstance(x, str) else x)
    s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
    return s.replace("", pd.NA)


def parse_bathrooms(text) -> float:
    """'1.5 shared baths' -> 1.5, 'Half-bath' -> 0.5."""
    if not isinstance(text, str):
        return float("nan")
    t = text.lower()
    if "half" in t:
        return 0.5
    m = re.search(r"\d+(\.\d+)?", t)
    return float(m.group()) if m else float("nan")


def bathroom_type(text) -> str | None:
    if not isinstance(text, str):
        return None
    t = text.lower()
    if "shared" in t:
        return "shared"
    if "private" in t:
        return "private"
    return "standard"


def license_status(lic) -> str:
    if not isinstance(lic, str) or not lic.strip():
        return "missing"
    if lic.strip().lower() == "exempt":
        return "exempt"
    return "registered"


def clean_listings(neighbourhood_names: set[str]) -> pd.DataFrame:
    df = pd.read_csv(LISTINGS_IN, low_memory=False)
    n0 = len(df)
    print(f"[listings] loaded {n0:,} rows x {df.shape[1]} cols")

    empty = df.columns[df.isna().all()].tolist()
    df = df.drop(columns=empty + [c for c in LISTINGS_DROP if c in df.columns])
    print(f"[listings] dropped {len(empty)} all-null cols: {empty}")

    df = df.drop_duplicates(subset="id")

    #price: '$1,234.00' -> 1234.0; non-positive prices are invalid
    df["price"] = pd.to_numeric(
        df["price"].astype("string").str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    df.loc[df["price"] <= 0, "price"] = pd.NA
    p_hi = df["price"].quantile(0.995)
    df["price_outlier"] = df["price"] > p_hi

    for c in BOOL_COLS:
        df[c] = df[c].map({"t": True, "f": False}).astype("boolean")

    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    df["bathrooms"] = df["bathrooms_text"].map(parse_bathrooms)
    df["bathroom_type"] = df["bathrooms_text"].map(bathroom_type)

    def n_amenities(a):
        try:
            return len(json.loads(a))
        except (TypeError, ValueError):
            return pd.NA
    df["amenities_count"] = df["amenities"].map(n_amenities).astype("Int64")

    df["license_status"] = df["license"].map(license_status)

    df["source"] = df["source"].fillna("city scrape")

    df.loc[df["number_of_reviews"] == 0, "reviews_per_month"] = 0.0

    bad_nights = df["minimum_nights"] > df["maximum_nights"]
    df.loc[bad_nights, "maximum_nights"] = pd.NA

    for c in TEXT_COLS:
        df[c] = clean_text(df[c])

    df = df.rename(columns={
        "neighbourhood_cleansed": "neighbourhood",
        "neighbourhood_group_cleansed": "borough",
    })

    in_nyc = df["latitude"].between(*NYC_LAT) & df["longitude"].between(*NYC_LON)
    df = df[in_nyc]

    unknown = ~df["neighbourhood"].isin(neighbourhood_names)
    if unknown.any():
        print(f"[listings] WARNING: {unknown.sum()} listings with neighbourhoods "
              f"not in geojson: {sorted(df.loc[unknown, 'neighbourhood'].unique())}")

    print(f"[listings] removed {n0 - len(df):,} rows; {len(df):,} remain")
    print(f"[listings] price missing: {df['price'].isna().mean():.1%}, "
          f"outlier threshold: ${p_hi:,.2f} ({df['price_outlier'].sum()} flagged)")
    print(f"[listings] min>max nights fixed: {bad_nights.sum()}")
    return df



def clean_reviews(listings: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(REVIEWS_IN, dtype={"reviewer_name": "string"})
    n0 = len(df)
    print(f"[reviews] loaded {n0:,} rows")

    df = df.drop_duplicates(subset="id")

    df = df[df["listing_id"].isin(listings["id"])]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    max_date = listings["last_scraped"].max()
    df = df[df["date"].notna() & (df["date"] <= max_date)]

    df["reviewer_name"] = clean_text(df["reviewer_name"])
    df["comments"] = clean_text(df["comments"])

    has_content = df["comments"].str.contains(r"\w", regex=True, na=False)
    df = df[has_content]

    df["comment_length"] = df["comments"].str.len().astype("Int64")

    df = df.sort_values(["listing_id", "date"]).reset_index(drop=True)
    print(f"[reviews] removed {n0 - len(df):,} rows; {len(df):,} remain")
    return df



def clean_geojson() -> dict:
    with open(GEOJSON_IN, encoding="utf-8") as f:
        gj = json.load(f)
    n0 = len(gj["features"])

    merged: dict[tuple[str, str], dict] = {}
    for feat in gj["features"]:
        geom = feat.get("geometry")
        props = feat.get("properties") or {}
        name = (props.get("neighbourhood") or "").strip()
        borough = (props.get("neighbourhood_group") or "").strip()
        if not geom or not name:
            continue

        if geom["type"] == "Polygon":
            polys = [geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            polys = geom["coordinates"]
        else:
            continue

        for poly in polys:
            for ring in poly:
                if ring and ring[0] != ring[-1]:
                    ring.append(ring[0])

        key = (name, borough)
        if key in merged:
            merged[key]["geometry"]["coordinates"].extend(polys)
        else:
            merged[key] = {
                "type": "Feature",
                "geometry": {"type": "MultiPolygon", "coordinates": polys},
                "properties": {"neighbourhood": name, "neighbourhood_group": borough},
            }

    features = sorted(merged.values(),
                      key=lambda f: (f["properties"]["neighbourhood_group"],
                                     f["properties"]["neighbourhood"]))
    print(f"[geojson] {n0} features -> {len(features)} unique neighbourhoods")
    return {"type": "FeatureCollection", "features": features}



def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    geo = clean_geojson()
    names = {f["properties"]["neighbourhood"] for f in geo["features"]}
    with open(OUT_DIR / "neighbourhoods_clean.geojson", "w", encoding="utf-8") as f:
        json.dump(geo, f)

    listings = clean_listings(names)
    listings.to_csv(OUT_DIR / "listings_clean.csv", index=False)

    reviews = clean_reviews(listings)
    reviews.to_csv(OUT_DIR / "reviews_clean.csv", index=False)

    print(f"\nCleaned files written to {OUT_DIR}")


if __name__ == "__main__":
    main()
