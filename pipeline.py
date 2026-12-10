"""
Shared settings for the pipeline: folder paths, the run order, and the check
every script runs before it starts.

Every pipeline script begins with:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import RAW, CLEAN, require

and calls require(...) on its input files. If an input is missing, the script
stops and names the step that produces it, so steps can't run out of order.
"""

import html
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded files, never edited (gitignored)
CLEAN = DATA / "clean"        # outputs of the cleaning and feature steps
RESULTS = ROOT / "results"    # model tables
FIGURES = ROOT / "figures"    # all plots
MPLCONFIG = ROOT / ".mplconfig"

# Run order. run_pipeline.py runs these top to bottom.
STEPS = [
    "01_data_collection/01_download_raw_data.py",
    "01_data_collection/02_get_census.py",
    "02_data_cleaning/01_clean_airbnb.py",
    "02_data_cleaning/02_clean_zillow.py",
    "02_data_cleaning/03_clean_zori.py",
    "03_feature_engineering/01_spatial_join.py",
    "03_feature_engineering/02_build_panel.py",
    "03_feature_engineering/03_prepare_listings.py",
    "03_feature_engineering/04_prelaw_review_activity.py",
    "04_eda/01_concentration_maps.py",
    "04_eda/02_borough_rent_trends.py",
    "04_eda/03_concentration_vs_rent_change.py",
    "04_eda/04_summary_stats.py",
    "05_modeling/01_rent_analysis.py",
    "05_modeling/02_model_prices.py",
    "06_database/01_build_database.py",
]

KAGGLE_2019 = ("manual download: Kaggle 'New York City Airbnb Open Data' "
               "(AB_NYC_2019.csv) into data/raw/ (see README)")

# Which step creates each file (used in the error message when one is missing)
PRODUCED_BY = {
    # raw
    "listings.csv": STEPS[0],
    "reviews.csv": STEPS[0],
    "neighbourhoods.geojson": STEPS[0],
    "Zip_zori_uc_sfrcondomfr_sm_month.csv": STEPS[0],
    "AB_NYC_2019.csv": KAGGLE_2019,
    # collection
    "nyc_zcta.geojson": STEPS[1],
    "census_acs_zcta.csv": STEPS[1],
    # cleaning
    "listings_clean.csv": STEPS[2],
    "reviews_clean.csv": STEPS[2],
    "neighbourhoods_clean.geojson": STEPS[2],
    "zillow_rent_monthly.csv": STEPS[3],
    "zillow_rent_annual.csv": STEPS[3],
    "zori_clean.csv": STEPS[4],
    # feature engineering
    "airbnb_listing_zip.csv": STEPS[5],
    "airbnb_zip_snapshots.csv": STEPS[5],
    "airbnb_zip_reviews_year.csv": STEPS[5],
    "airbnb_concentration.csv": STEPS[6],
    "rent_panel.csv": STEPS[6],
    "listings_model.csv": STEPS[7],
    "airbnb_zip_prelaw_reviews.csv": STEPS[8],
}


def require(*paths: Path) -> None:
    """Stop with a clear message if any input file is missing."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if not missing:
        return
    lines = ["Missing input file(s). Run the earlier step first:"]
    for p in missing:
        step = PRODUCED_BY.get(p.name, "an earlier pipeline step")
        rel = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
        lines.append(f"  {rel}  <-  {step}")
    sys.exit("\n".join(lines))


# ---------------------------------------------------------------- shared text cleaning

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
