# Airbnb and Rents in New York City (CS439 Final Project)

Two questions, one per half of the project:

1. **Airbnb pricing:** what predicts the nightly price of an NYC Airbnb listing?
   (Eesha: price models for short-stay and monthly listings.)
2. **Airbnb and rents:** do ZIP codes with more Airbnb have higher rents, and what happened
   to rents after NYC's **Local Law 18** (enforced September 2023) removed most short-term
   rentals? (Annika: Zillow and Census data, spatial joins, panel regression,
   difference-in-differences.)

This README explains how to reproduce every result from the raw data, in order.

---

## 1. Setup

**Python 3.11+** (developed on 3.13). Install the packages:

```
pip install pandas numpy geopandas shapely pyogrio matplotlib scipy statsmodels linearmodels "psycopg[binary]" scikit-learn xgboost shap vaderSentiment
```

**PostgreSQL** (any recent version; developed on 18) is needed only for the last step
(the database). PostGIS is **not** required.

## 2. How the project is organized

The code is split into numbered folders that follow the stages of an ML pipeline. Both the
folders and the files inside them are numbered in the order they run:

```
01_data_collection/        get the raw data
    01_download_raw_data.py
    02_get_census.py
02_data_cleaning/          clean each raw source
    01_clean_airbnb.py
    02_clean_zillow.py
    03_clean_zori.py
03_feature_engineering/    joins, concentration measures, model tables
    01_spatial_join.py
    02_build_panel.py
    03_prepare_listings.py
    04_prelaw_review_activity.py
04_eda/                    exploratory figures
    01_concentration_maps.py
    02_borough_rent_trends.py
    03_concentration_vs_rent_change.py
    04_summary_stats.py
05_modeling/               the rent models and the price models
    01_rent_analysis.py
    02_model_prices.py
06_database/               load everything into PostgreSQL
    01_build_database.py

pipeline.py       shared paths, the official step order, and the input check
run_pipeline.py   runs every step in order

data/raw/         downloaded raw files (gitignored)
data/clean/       outputs of the cleaning and feature steps
results/          regression tables
figures/          all figures
```

**Run order is enforced.** Every script checks that its input files exist before it
starts. If you run a step too early, it stops and tells you which step to run first:

```
Missing input file(s). Run the earlier step first:
  data\clean\rent_panel.csv  <-  03_feature_engineering/02_build_panel.py
```

## 3. Get the raw data

Step 1 (`01_data_collection/01_download_raw_data.py`) downloads these into `data/raw/`
automatically, and skips files that are already there:

| File | Source |
|---|---|
| `listings.csv`, `reviews.csv`, `neighbourhoods.geojson` | [Inside Airbnb](https://insideairbnb.com/get-the-data/), New York City, September 2026 scrape |
| `Zip_zori_uc_sfrcondomfr_sm_month.csv` | [Zillow Research](https://www.zillow.com/research/data/), ZORI, ZIP level, smoothed, all homes + multifamily |

**One file must be downloaded by hand:** `AB_NYC_2019.csv`, from Kaggle's "New York City
Airbnb Open Data" (the Inside Airbnb July 2019 scrape). Put it in `data/raw/`.

Census data and ZIP code boundaries are downloaded by `02_get_census.py` (step 2). It
caches the Census responses in `data/raw/census/`.

**Census API key.** Step 2 needs a free key from
https://api.census.gov/data/key_signup.html to download ACS data. Set it in your terminal
before running (don't save it in a project file):

```
# PowerShell
$env:CENSUS_API_KEY = "your-key"
# macOS / Linux
export CENSUS_API_KEY="your-key"
```

Without a key, step 2 still downloads the ZIP boundaries and keeps the committed
`census_acs_zcta.csv`.

## 4. Running the pipeline

Run everything from the project root.

**Option A: all steps at once**

```
python run_pipeline.py              # run every step in order, stop at the first failure
python run_pipeline.py --list       # show the numbered steps
python run_pipeline.py --from 6     # start at step 6 (earlier outputs must already exist)
python run_pipeline.py --to 10      # stop after step 10
```

Step 16 (the database) is skipped unless `PGPASSWORD` is set (see section 6).

**Option B: one script at a time, in this order**

```
python 01_data_collection/01_download_raw_data.py      # 1
python 01_data_collection/02_get_census.py             # 2   (CENSUS_API_KEY for ACS)
python 02_data_cleaning/01_clean_airbnb.py             # 3
python 02_data_cleaning/02_clean_zillow.py             # 4
python 02_data_cleaning/03_clean_zori.py               # 5   (optional)
python 03_feature_engineering/01_spatial_join.py       # 6
python 03_feature_engineering/02_build_panel.py        # 7
python 03_feature_engineering/03_prepare_listings.py   # 8
python 03_feature_engineering/04_prelaw_review_activity.py  # 9
python 04_eda/01_concentration_maps.py                 # 10
python 04_eda/02_borough_rent_trends.py                # 11
python 04_eda/03_concentration_vs_rent_change.py       # 12
python 04_eda/04_summary_stats.py                      # 13
python 05_modeling/01_rent_analysis.py                 # 14
python 05_modeling/02_model_prices.py                  # 15
python 06_database/01_build_database.py                # 16  (PostgreSQL + PGPASSWORD)
```

The pricing half (steps 8 and 15) depends only on step 3, so it can run any time after it.

### What each step does and produces

Outputs go to `data/clean/` unless another folder is shown.

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_data_collection/01_download_raw_data.py` | Downloads the Inside Airbnb and Zillow raw files and unzips them. | `data/raw/listings.csv`, `reviews.csv`, `neighbourhoods.geojson`, `Zip_zori_uc_sfrcondomfr_sm_month.csv` |
| 2 | `01_data_collection/02_get_census.py` | Downloads ZIP code boundaries (Census ZCTAs) and assigns each to a borough. Downloads ACS 5-year data (income, population, housing units, % renters, education, race) for 2015–2024. | `nyc_zcta.geojson`, `census_acs_zcta.csv` |
| 3 | `02_data_cleaning/01_clean_airbnb.py` | Cleans the Inside Airbnb files: drops empty columns, parses prices, dates and booleans, extracts bathrooms, cleans review text, merges duplicate neighbourhood polygons. Takes about 1 minute. | `listings_clean.csv`, `reviews_clean.csv`, `neighbourhoods_clean.geojson` |
| 4 | `02_data_cleaning/02_clean_zillow.py` | Keeps the 155 NYC ZIPs and reshapes Zillow rent to one row per ZIP per month. Fills short internal gaps and adds log rent and growth rates. | `zillow_rent_monthly.csv`, `zillow_rent_annual.csv` |
| 5 | `02_data_cleaning/03_clean_zori.py` | An alternative Zillow cleaning. Optional: nothing later uses its output. | `zori_clean.csv` |
| 6 | `03_feature_engineering/01_spatial_join.py` | Assigns every Airbnb listing (2019 and 2026 snapshots) to a ZIP code and counts listings per ZIP. | `airbnb_listing_zip.csv`, `airbnb_zip_snapshots.csv`, `airbnb_zip_reviews_year.csv` |
| 7 | `03_feature_engineering/02_build_panel.py` | Computes Airbnb concentration (entire-home listings per 1,000 housing units). Builds the ZIP × month analysis panel with Census controls. | `airbnb_concentration.csv`, `rent_panel.csv` |
| 8 | `03_feature_engineering/03_prepare_listings.py` | Builds the listing table for price prediction: stay type, amenity flags, review sentiment (VADER). | `listings_model.csv` |
| 9 | `03_feature_engineering/04_prelaw_review_activity.py` | A pre-law Airbnb measure closer to the law than 2019: entire-home reviews per 1,000 housing units, Sept 2022–Aug 2023. Also checks the method against the full 2019 snapshot. Robustness only; see the caveat in section 5. | `airbnb_zip_prelaw_reviews.csv`, `results/review_measure_validation.csv` |
| 10 | `04_eda/01_concentration_maps.py` | Maps Airbnb concentration by ZIP before and after Local Law 18. | `figures/airbnb_concentration_maps.png` |
| 11 | `04_eda/02_borough_rent_trends.py` | Rent trends by borough: median ZIP rent since 2019, and % change since Aug 2023 (the month before Local Law 18). Each line uses a fixed set of ZIPs so new Zillow ZIPs don't cause jumps. | `figures/borough_rent_trends.png`, `results/borough_rent_trends.csv` |
| 12 | `04_eda/03_concentration_vs_rent_change.py` | Scatter of each ZIP's 2019 Airbnb concentration against its rent change since Aug 2023, with an OLS line and 95% confidence band. A raw association with no controls. | `figures/concentration_vs_rent_change.png`, `results/concentration_vs_rent_change.csv` |
| 13 | `04_eda/04_summary_stats.py` | Summary-statistics table by borough (mean and SD across ZIPs): rent, rent change since Aug 2023, Airbnb concentration in 2019 and 2026, and the Census controls. | `results/summary_stats_by_borough.md` (paste into the report), `results/summary_stats_by_borough.csv` |
| 14 | `05_modeling/01_rent_analysis.py` | Runs the rent models (see section 5) and draws the event-study figures. | `results/rent_regressions.txt` (readable), `results/rent_regressions.csv`, `results/event_study.csv`, `figures/event_study_rent.png`, `figures/event_study_baselines.png` |
| 15 | `05_modeling/02_model_prices.py` | Price models (baseline, ridge, random forest, XGBoost) with grouped cross-validation, plus SHAP explanations. | `figures/price_metrics.csv`, `figures/pred_vs_actual.png`, `figures/shap_summary*.png`, `figures/price_by_borough_room.png`, `figures/nlp_comparison.png` |
| 16 | `06_database/01_build_database.py` | Loads everything into PostgreSQL: 10 tables with primary keys, foreign keys and indexes. | PostgreSQL database `cs439` |

### Shortcut: skip the slow or credentialed steps

These cleaned files are committed to the repo, so you can start partway through:

- `listings_clean.csv`, `neighbourhoods_clean.geojson`, `listings_model.csv`: run step 15 directly.
- `zillow_rent_*.csv`, `census_acs_zcta.csv`, `nyc_zcta.geojson`, `airbnb_*.csv`, `rent_panel.csv`, `airbnb_zip_prelaw_reviews.csv`: run steps 10–14 (`python run_pipeline.py --from 10 --to 14`) with no raw data and no Census key.

`reviews_clean.csv` (about 300 MB) is too large for GitHub; regenerate it with step 3. Steps 9 and 16 need it.

## 5. The rent analysis (step 14)

Sample: Zillow ZIP × month panel, **January 2022 onward**, ZIPs observed both before and
after the law (113 ZIPs). Outcome: log rent. Every model has **ZIP and month fixed
effects**, and standard errors are **clustered by ZIP**.

| Model | Question |
|---|---|
| (1)–(2) Panel regression | Are rents higher where Airbnb is more concentrated? (with and without ACS controls) |
| (3) Difference-in-differences | After Local Law 18, did rents change differently in ZIPs that had more Airbnb before it? |
| (4)–(5), (7)–(8) Robustness | Top third vs. the rest; ZIPs with complete data; seasonally adjusted rent; concentration-specific trend |
| (6) Placebo | Same as (3) with a fake law date (Sept 2022), using pre-law data only. Should find nothing. |
| Event study | Month-by-month version of (3). The **pre-trend check** tests whether all pre-law months are jointly zero. |
| (9)–(10) 2022–23 baseline | (3) and (6) with Airbnb measured as Sept 2022–Aug 2023 reviews (step 9), not the 2019 snapshot, plus its own event study |

**Result in one line:** after Local Law 18, high-Airbnb ZIPs saw about 1.5% lower rent
than other ZIPs per standard deviation of pre-law concentration. This holds
across specifications. **However, the pre-trend check and the placebo both fail**:
high-Airbnb ZIPs were already falling behind from mid-2022. Read this as an association,
not the causal effect of the law. Full numbers: `results/rent_regressions.txt`.

**2022–23 baseline (robustness).** The 2019 snapshot is four years before the law and
before COVID. Using Airbnb reviews from the 12 months before the law instead, the DiD
keeps its sign and stays significant but is about half as large (−0.78% per SD, vs.
−1.64%). The pre-trend is much weaker (F = 3.2 vs. 12.2) but still fails, and so does
the placebo (−0.36% vs. −1.04%). **Caveat:** the reviews come from the 2026 scrape, so
listings the law removed are missing. Checked against the full 2019 snapshot, this
method captures only about 12% of review activity but still ranks ZIPs reasonably well
(rank correlation 0.83). See `results/review_measure_validation.csv`.

## 6. The database (step 16)

Plain PostgreSQL. Spatial joins are done in Python (step 6); the database stores the
results. ZIP and neighbourhood outlines are stored as GeoJSON in `JSONB` columns.

Tables: `zcta`, `neighbourhoods`, `listings`, `listings_2019`, `reviews`,
`zillow_rent_monthly`, `census_acs`, `airbnb_zip_snapshots`, `airbnb_concentration`,
`rent_panel`.

Set your PostgreSQL password, then run:

```
# PowerShell
$env:PGPASSWORD = "your-postgres-password"
python 06_database/01_build_database.py
```

The script connects as `postgres` on `localhost` by default and creates a database called
`cs439` if it doesn't exist. Override with `PGUSER`, `PGHOST`, `PGPORT` or `PGDATABASE`.
It drops and recreates its tables on every run.

To preview without a database, run `python 06_database/01_build_database.py --dry-run`.
It runs every data step and prints the SQL.
