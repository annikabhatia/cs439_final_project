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

## 2. Get the raw data

Put these files in `data/` (the folder is gitignored, so they are not in the repo):

| File | Source |
|---|---|
| `listings.csv`, `reviews.csv`, `neighbourhoods.geojson` | [Inside Airbnb](https://insideairbnb.com/get-the-data/), New York City, September 2026 scrape. Unzip `listings.csv.gz` and `reviews.csv.gz`. |
| `AB_NYC_2019.csv` | Kaggle, "New York City Airbnb Open Data" (Inside Airbnb July 2019 scrape) |
| `Zip_zori_uc_sfrcondomfr_sm_month.csv` | [Zillow Research](https://www.zillow.com/research/data/), ZORI, ZIP level, smoothed, all homes + multifamily. Direct link: https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv |

Census data and ZIP code boundaries are downloaded automatically by `get_census.py` (step 3).

**Census API key.** Step 3 needs a free key from
https://api.census.gov/data/key_signup.html. Set it in your terminal before running
(don't save it in a project file):

```
# PowerShell
$env:CENSUS_API_KEY = "your-key"
# macOS / Linux
export CENSUS_API_KEY="your-key"
```

## 3. Run order

Run from the project root, in this order. Each step reads the outputs of the steps
before it. All outputs go to `data/clean/`, `results/` or `figures/`.

```
python clean_data.py          # 1
python clean_zillow.py        # 2
python get_census.py          # 3  (needs CENSUS_API_KEY)
python spatial_join.py        # 4
python build_panel.py         # 5
python rent_analysis.py       # 6
python prepare_listings.py    # 7
python model_prices.py        # 8
python building_database.py   # 9  (needs PostgreSQL + PGPASSWORD)
```

Steps 7–8 (pricing) depend only on step 1, so they can run any time after it.

### What each step does and produces

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `clean_data.py` | Cleans the Inside Airbnb files: drops empty columns, parses prices/dates/booleans, extracts bathrooms, cleans review text, merges duplicate neighbourhood polygons. ~1 min. | `data/clean/listings_clean.csv`, `reviews_clean.csv`, `neighbourhoods_clean.geojson` |
| 2 | `clean_zillow.py` | Keeps the 155 NYC ZIPs, reshapes Zillow rent to one row per ZIP per month, fills short internal gaps, adds log rent and growth rates. | `zillow_rent_monthly.csv`, `zillow_rent_annual.csv` |
| 3 | `get_census.py` | Downloads ZIP code boundaries (Census ZCTAs) and assigns each to a borough; downloads ACS 5-year data (income, population, housing units, % renters, education, race) for 2015–2024. | `nyc_zcta.geojson`, `census_acs_zcta.csv` |
| 4 | `spatial_join.py` | Assigns every Airbnb listing (2019 and 2026 snapshots) to a ZIP code and counts listings per ZIP. | `airbnb_listing_zip.csv`, `airbnb_zip_snapshots.csv`, `airbnb_zip_reviews_year.csv` |
| 5 | `build_panel.py` | Computes Airbnb concentration (entire-home listings per 1,000 housing units) and builds the ZIP × month analysis panel with Census controls. | `airbnb_concentration.csv`, `rent_panel.csv` |
| 6 | `rent_analysis.py` | Runs the rent models (see section 4) and makes the rent figures. | `results/rent_regressions.txt` (readable), `results/rent_regressions.csv`, `results/event_study.csv`, `figures/airbnb_concentration_maps.png`, `figures/event_study_rent.png` |
| 7 | `prepare_listings.py` | Builds the listing table for price prediction: stay type, amenity flags, review sentiment (VADER). | `data/clean/listings_model.csv` |
| 8 | `model_prices.py` | Price models (baseline, ridge, random forest, XGBoost) with grouped cross-validation; SHAP explanations. | `figures/price_metrics.csv`, `figures/pred_vs_actual.png`, `figures/shap_summary*.png`, `figures/price_by_borough_room.png`, `figures/nlp_comparison.png` |
| 9 | `building_database.py` | Loads everything into PostgreSQL: 10 tables with primary/foreign keys and indexes. | PostgreSQL database `cs439` |

`clean_zori.py` is an alternative Zillow cleaning script (writes `zori_clean.csv`).
The rent analysis uses `clean_zillow.py`'s output; you don't need to run both.

### Shortcut: skip the slow or credentialed steps

These cleaned files are committed to the repo, so you can start partway through:

- `listings_clean.csv`, `neighbourhoods_clean.geojson`, `listings_model.csv`: start the pricing half at step 8.
- `zillow_rent_*.csv`, `census_acs_zcta.csv`, `nyc_zcta.geojson`, `airbnb_*.csv`, `rent_panel.csv`: run step 6 directly, with no raw data and no Census key.

`reviews_clean.csv` (~300 MB) is too large for GitHub; regenerate it with step 1.

## 4. The rent analysis (step 6)

Sample: Zillow ZIP × month panel, **January 2022 onward**, ZIPs observed both before and
after the law (113 ZIPs). Outcome: log rent. Every model has **ZIP and month fixed
effects**, and standard errors are **clustered by ZIP**.

| Model | Question |
|---|---|
| (1)–(2) Panel regression | Are rents higher where Airbnb is more concentrated? (with and without ACS controls) |
| (3) Difference-in-differences | After Local Law 18, did rents change differently in ZIPs that had more Airbnb before it? |
| (4)–(5), (7)–(8) Robustness | Top-third vs. the rest; ZIPs with complete data; seasonally adjusted rent; concentration-specific trend |
| (6) Placebo | Same as (3) with a fake law date (Sept 2022), using pre-law data only. Should find nothing. |
| Event study | Month-by-month version of (3); the **pre-trend check** tests that all pre-law months are jointly zero |

**Result in one line:** after Local Law 18, high-Airbnb ZIPs saw about 1.5% lower rent
relative to other ZIPs per standard deviation of pre-law concentration, consistently
across specifications. **However, the pre-trend check and the placebo both fail**:
high-Airbnb ZIPs were already falling behind from mid-2022. Read this as an association,
not the causal effect of the law. Full numbers: `results/rent_regressions.txt`.

## 5. The database (step 9)

Plain PostgreSQL. Spatial joins are done in Python (step 4); the database stores the
results. ZIP and neighbourhood outlines are stored as GeoJSON in `JSONB` columns.

Tables: `zcta`, `neighbourhoods`, `listings`, `listings_2019`, `reviews`,
`zillow_rent_monthly`, `census_acs`, `airbnb_zip_snapshots`, `airbnb_concentration`,
`rent_panel`.

Set your PostgreSQL password, then run:

```
# PowerShell
$env:PGPASSWORD = "your-postgres-password"
python building_database.py
```

The script connects as `postgres` on `localhost` by default and creates a database called
`cs439` if it doesn't exist. Override with `PGUSER`, `PGHOST`, `PGPORT` or `PGDATABASE`.
It drops and recreates its tables on every run.

To preview without a database: `python building_database.py --dry-run` (runs every data
step and prints the SQL).

## 6. Repository layout

```
clean_data.py, clean_zillow.py, clean_zori.py, get_census.py   data cleaning and download
spatial_join.py, build_panel.py                                 joins and analysis panel
rent_analysis.py                                                rent models and figures
prepare_listings.py, model_prices.py                            price models
building_database.py                                            PostgreSQL build
data/            raw data (gitignored); data/clean/ = cleaned outputs
results/         regression tables
figures/         all figures
```
