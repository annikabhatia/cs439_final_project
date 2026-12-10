"""
Build the listing table used for price prediction.

Reads data/clean/listings_clean.csv, drops missing and extreme prices, and
adds stay type, amenity indicators, imputed size and review-score fields, and
review-level VADER sentiment when a reviews file is available.

Writes data/clean/listings_model.csv.

Usage:
    python 03_feature_engineering/03_prepare_listings.py
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW, clean_text  # noqa: E402

LISTINGS_IN = CLEAN / "listings_clean.csv"
OUT_PATH = CLEAN / "listings_model.csv"

REVIEW_SCORE_COLS = [
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
]

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def parse_amenities(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        items = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    return [str(item) for item in items]


def amenity_slug(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.lower()).strip("_")[:40]
    return slug or "amenity"


def reviews_path() -> Path | None:
    for path in (
        CLEAN / "reviews_clean.csv",
        RAW / "reviews.csv",
        RAW / "reviews.csv.gz",
    ):
        if path.exists():
            return path
    return None


def aggregate_reviews(path: Path, listing_ids: set[str], max_date: pd.Timestamp) -> pd.DataFrame:
    """One row per listing: count, mean comment length, mean VADER compound."""
    sia = SentimentIntensityAnalyzer()
    totals = defaultdict(lambda: [0, 0, 0.0])
    seen: set[str] = set()
    kept = 0
    reader = pd.read_csv(
        path,
        usecols=["listing_id", "id", "date", "comments"],
        dtype={"listing_id": "string", "id": "string", "comments": "string"},
        chunksize=100_000,
    )
    for chunk_n, chunk in enumerate(reader, start=1):
        chunk = chunk[chunk["listing_id"].isin(listing_ids)]
        chunk = chunk[~chunk["id"].isin(seen)]
        seen.update(chunk["id"].dropna().tolist())
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"].notna() & (chunk["date"] <= max_date)]
        comments = clean_text(chunk["comments"])
        ok = comments.str.contains(r"\w", regex=True, na=False)
        comments = comments[ok]
        listing_id = chunk.loc[ok, "listing_id"].to_numpy()
        for lid, text in zip(listing_id, comments.to_numpy()):
            rec = totals[lid]
            rec[0] += 1
            rec[1] += len(text)
            rec[2] += sia.polarity_scores(text)["compound"]
        kept += int(ok.sum())
        print(f"[reviews] chunk {chunk_n}: {kept:,} comments kept")

    rows = [
        {
            "id": lid,
            "review_count": rec[0],
            "mean_comment_length": rec[1] / rec[0],
            "review_sentiment": rec[2] / rec[0],
        }
        for lid, rec in totals.items()
        if rec[0]
    ]
    print(f"[reviews] {kept:,} comments across {len(rows):,} listings from {path.name}")
    return pd.DataFrame(rows)


def build_model_table() -> pd.DataFrame:
    df = pd.read_csv(LISTINGS_IN, dtype={"id": "string"}, low_memory=False)
    n0 = len(df)
    max_date = pd.to_datetime(df["last_scraped"], errors="coerce").max()
    print(f"[listings] loaded {n0:,} rows; scrape through {max_date:%Y-%m-%d}")

    missing_price = df["price"].isna()
    df = df[~missing_price].copy()
    print(f"[listings] dropped {int(missing_price.sum()):,} rows with missing price")

    lo, hi = df["price"].quantile([0.01, 0.99])
    outside = ~df["price"].between(lo, hi)
    df = df[~outside].copy()
    print(f"[listings] dropped {int(outside.sum()):,} prices outside "
          f"${lo:,.2f}–${hi:,.2f}")

    missing_nights = df["minimum_nights"].isna()
    df = df[~missing_nights].copy()
    if missing_nights.any():
        print(f"[listings] dropped {int(missing_nights.sum()):,} rows with missing minimum nights")

    df["log_price"] = np.log(df["price"].astype(float))
    df["stay_type"] = df["minimum_nights"].ge(30).map({True: "monthly", False: "short_stay"})
    print(df["stay_type"].value_counts().to_string())

    parsed = df["amenities"].map(parse_amenities)
    counts = Counter()
    for items in parsed:
        counts.update(set(items))
    top = [name for name, _ in counts.most_common(30)]
    used = {}
    for name in top:
        slug = amenity_slug(name)
        column = f"amenity_{slug}"
        while column in used:
            column += "_2"
        used[column] = name
        present = parsed.map(lambda items, name=name: name in items)
        df[column] = present.astype(int)
    print(f"[listings] {len(used)} amenity indicators")

    df["shared_bath"] = (df["bathroom_type"] == "shared").astype(int)
    df["no_reviews"] = df["number_of_reviews"].fillna(0).eq(0).astype(int)
    df["superhost_missing"] = df["host_is_superhost"].isna().astype(int)
    df["host_is_superhost"] = df["host_is_superhost"].fillna(False).astype(int)
    years = df["hosts_time_as_host_years"].fillna(0)
    months = df["hosts_time_as_host_months"].fillna(0)
    df["host_tenure_years"] = years + months / 12
    df["host_listing_count"] = df["calculated_host_listings_count"]
    df["description_missing"] = df["description"].isna().astype(int)
    df["description"] = df["description"].fillna("")

    for col in ("bedrooms", "beds", "bathrooms"):
        df[f"{col}_missing"] = df[col].isna().astype(int)
        median = df[col].median()
        filled = int(df[col].isna().sum())
        df[col] = df[col].fillna(median)
        print(f"[listings] imputed {filled:,} missing {col} with median {median:g}")

    for col in REVIEW_SCORE_COLS:
        df[col] = df[col].fillna(df[col].median())

    path = reviews_path()
    if path is None:
        print("[reviews] no reviews file found; sentiment columns left empty")
        df["review_count"] = 0
        df["mean_comment_length"] = pd.NA
        df["review_sentiment"] = pd.NA
    else:
        summary = aggregate_reviews(path, set(df["id"]), max_date)
        df = df.merge(summary, on="id", how="left")
        df["review_count"] = df["review_count"].fillna(0).astype(int)
        matched = df["review_sentiment"].notna().sum()
        print(f"[reviews] sentiment joined for {matched:,} of {len(df):,} listings")

    keep = [
        "id", "description", "description_missing", "neighbourhood", "borough",
        "latitude", "longitude", "room_type", "stay_type", "minimum_nights",
        "price", "log_price", "accommodates", "bedrooms", "beds", "bathrooms",
        "bedrooms_missing", "beds_missing", "bathrooms_missing", "shared_bath",
        "amenities_count", "host_is_superhost", "superhost_missing",
        "host_tenure_years", "host_listing_count", "no_reviews", "review_count",
        "mean_comment_length", "review_sentiment", *REVIEW_SCORE_COLS, *used,
    ]
    return df[keep].sort_values(["stay_type", "neighbourhood", "id"]).reset_index(drop=True)


def main():
    model = build_model_table()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {len(model):,} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
