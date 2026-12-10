"""
Builds the project's PostgreSQL database from the cleaned files.

Tables
    zcta                  NYC ZIP codes, with polygon outline as GeoJSON (JSONB)
    neighbourhoods        Inside Airbnb neighbourhood polygons
    listings              Airbnb listings, Sept 2026 snapshot
    listings_2019         Airbnb listings, July 2019 snapshot
    reviews               Airbnb reviews (~1M rows)
    zillow_rent_monthly   Zillow rent index, ZIP x month
    census_acs            ACS 5-year estimates, ZIP x year
    airbnb_zip_snapshots  Airbnb activity per ZIP, 2019 and 2026
    airbnb_concentration  entire-home listings per 1,000 housing units
    rent_panel            ZIP x month analysis panel (rent_analysis.py input)

Plain PostgreSQL, no PostGIS: spatial work (assigning listings to ZIPs) is
done in Python by spatial_join.py, and the database stores the results. Each
listing's ZIP is a column; latitude/longitude are ordinary numeric columns;
ZIP and neighbourhood outlines are stored as GeoJSON (JSONB) for mapping.

Indexes: primary keys on every table, foreign keys to zcta/listings, and
B-tree indexes on the join/filter columns (zip, dates, listing_id, room_type,
host_id, latitude/longitude).

Connection uses the standard PostgreSQL environment variables, so no password
lives in this file:
    PGHOST (default localhost), PGPORT (5432), PGUSER (postgres),
    PGPASSWORD, PGDATABASE (default cs439; created if missing)

Step 6.1. Prerequisites: a running PostgreSQL server, and the outputs of
steps 1.2 through 3.2 (data/clean/) plus data/raw/AB_NYC_2019.csv.

Usage:
    python 06_database/01_build_database.py            build (drops and recreates tables)
    python 06_database/01_build_database.py --dry-run  run every data step, print
                                                       the SQL, don't connect to a database
"""

import argparse
import io
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, RAW, require  # noqa: E402

CHUNK_ROWS = 100_000

# ---------------------------------------------------------------- schema
# Each table: ordered (column, SQL type) pairs. The loader selects exactly
# these columns from the source file, in this order.

ZIP = "CHAR(5)"

TABLES = {
    "zcta": [
        ("zip", f"{ZIP} PRIMARY KEY"),
        ("borough", "TEXT NOT NULL"),
        ("land_sq_mi", "DOUBLE PRECISION"),
        ("pct_land_in_borough", "DOUBLE PRECISION"),
        ("geojson", "JSONB NOT NULL"),
    ],
    "neighbourhoods": [
        ("neighbourhood", "TEXT NOT NULL"),
        ("borough", "TEXT NOT NULL"),
        ("geojson", "JSONB NOT NULL"),
    ],
    "listings": [
        ("id", "BIGINT PRIMARY KEY"),
        ("name", "TEXT"),
        ("host_id", "BIGINT"),
        ("host_name", "TEXT"),
        ("host_is_superhost", "BOOLEAN"),
        ("host_listings_count", "INTEGER"),
        ("calculated_host_listings_count", "INTEGER"),
        ("neighbourhood", "TEXT"),
        ("borough", "TEXT"),
        ("zip", f"{ZIP} REFERENCES zcta(zip)"),
        ("latitude", "DOUBLE PRECISION NOT NULL"),
        ("longitude", "DOUBLE PRECISION NOT NULL"),
        ("property_type", "TEXT"),
        ("room_type", "TEXT"),
        ("accommodates", "INTEGER"),
        ("bedrooms", "DOUBLE PRECISION"),
        ("beds", "DOUBLE PRECISION"),
        ("bathrooms", "DOUBLE PRECISION"),
        ("bathroom_type", "TEXT"),
        ("amenities_count", "INTEGER"),
        ("price", "NUMERIC(10, 2)"),
        ("price_outlier", "BOOLEAN"),
        ("minimum_nights", "BIGINT"),
        ("maximum_nights", "BIGINT"),
        ("availability_365", "INTEGER"),
        ("number_of_reviews", "INTEGER"),
        ("number_of_reviews_ltm", "INTEGER"),
        ("first_review", "DATE"),
        ("last_review", "DATE"),
        ("review_scores_rating", "DOUBLE PRECISION"),
        ("reviews_per_month", "DOUBLE PRECISION"),
        ("estimated_occupancy_l365d", "INTEGER"),
        ("estimated_revenue_l365d", "DOUBLE PRECISION"),
        ("license", "TEXT"),
        ("license_status", "TEXT"),
        ("last_scraped", "DATE"),
    ],
    "listings_2019": [
        ("id", "BIGINT PRIMARY KEY"),
        ("name", "TEXT"),
        ("host_id", "BIGINT"),
        ("host_name", "TEXT"),
        ("calculated_host_listings_count", "INTEGER"),
        ("neighbourhood", "TEXT"),
        ("borough", "TEXT"),
        ("zip", f"{ZIP} REFERENCES zcta(zip)"),
        ("latitude", "DOUBLE PRECISION NOT NULL"),
        ("longitude", "DOUBLE PRECISION NOT NULL"),
        ("room_type", "TEXT"),
        ("price", "NUMERIC(10, 2)"),
        ("minimum_nights", "BIGINT"),
        ("availability_365", "INTEGER"),
        ("number_of_reviews", "INTEGER"),
        ("last_review", "DATE"),
        ("reviews_per_month", "DOUBLE PRECISION"),
    ],
    "reviews": [
        ("id", "BIGINT PRIMARY KEY"),
        ("listing_id", "BIGINT NOT NULL REFERENCES listings(id)"),
        ("date", "DATE NOT NULL"),
        ("reviewer_id", "BIGINT"),
        ("reviewer_name", "TEXT"),
        ("comments", "TEXT"),
        ("comment_length", "INTEGER"),
    ],
    "zillow_rent_monthly": [
        ("zip", f"{ZIP} NOT NULL REFERENCES zcta(zip)"),
        ("date", "DATE NOT NULL"),
        ("borough", "TEXT"),
        ("rent", "DOUBLE PRECISION NOT NULL"),
        ("log_rent", "DOUBLE PRECISION"),
        ("rent_mom_pct", "DOUBLE PRECISION"),
        ("rent_yoy_pct", "DOUBLE PRECISION"),
        ("interpolated", "BOOLEAN"),
        ("zip_first_month", "DATE"),
    ],
    "census_acs": [
        ("zip", f"{ZIP} NOT NULL REFERENCES zcta(zip)"),
        ("acs_year", "SMALLINT NOT NULL"),
        ("population", "INTEGER"),
        ("low_population", "BOOLEAN"),
        ("median_age", "DOUBLE PRECISION"),
        ("median_household_income", "DOUBLE PRECISION"),
        ("median_gross_rent", "DOUBLE PRECISION"),
        ("median_home_value", "DOUBLE PRECISION"),
        ("housing_units", "INTEGER"),
        ("occupied_units", "INTEGER"),
        ("renter_occupied_units", "INTEGER"),
        ("pct_renter", "DOUBLE PRECISION"),
        ("pct_vacant", "DOUBLE PRECISION"),
        ("pct_bachelors_plus", "DOUBLE PRECISION"),
        ("pct_white_nh", "DOUBLE PRECISION"),
        ("pct_black_nh", "DOUBLE PRECISION"),
        ("pct_asian_nh", "DOUBLE PRECISION"),
        ("pct_hispanic", "DOUBLE PRECISION"),
        ("median_household_income_topcoded", "BOOLEAN"),
        ("median_home_value_topcoded", "BOOLEAN"),
        ("median_gross_rent_topcoded", "BOOLEAN"),
    ],
    "airbnb_zip_snapshots": [
        ("zip", f"{ZIP} NOT NULL REFERENCES zcta(zip)"),
        ("snapshot_year", "SMALLINT NOT NULL"),
        ("borough", "TEXT"),
        ("n_listings", "INTEGER"),
        ("n_entire_home", "INTEGER"),
        ("n_private_room", "INTEGER"),
        ("n_short_term", "INTEGER"),
        ("n_active", "INTEGER"),
        ("n_multi_listing_host", "INTEGER"),
        ("median_price", "DOUBLE PRECISION"),
        ("median_price_entire_home", "DOUBLE PRECISION"),
        ("pct_entire_home", "DOUBLE PRECISION"),
        ("listings_per_sq_mi", "DOUBLE PRECISION"),
    ],
    "airbnb_concentration": [
        ("zip", f"{ZIP} NOT NULL REFERENCES zcta(zip)"),
        ("snapshot_year", "SMALLINT NOT NULL"),
        ("acs_year", "SMALLINT"),
        ("housing_units", "INTEGER"),
        ("low_population", "BOOLEAN"),
        ("n_listings", "INTEGER"),
        ("n_entire_home", "INTEGER"),
        ("n_short_term", "INTEGER"),
        ("entire_home_per_1k_units", "DOUBLE PRECISION"),
        ("listings_per_1k_units", "DOUBLE PRECISION"),
        ("short_term_per_1k_units", "DOUBLE PRECISION"),
    ],
    "rent_panel": [
        ("zip", f"{ZIP} NOT NULL REFERENCES zcta(zip)"),
        ("date", "DATE NOT NULL"),
        ("borough", "TEXT"),
        ("rent", "DOUBLE PRECISION"),
        ("log_rent", "DOUBLE PRECISION"),
        ("log_rent_sa", "DOUBLE PRECISION"),
        ("interpolated", "BOOLEAN"),
        ("conc_pre", "DOUBLE PRECISION"),
        ("conc_post", "DOUBLE PRECISION"),
        ("conc", "DOUBLE PRECISION"),
        ("post", "SMALLINT"),
        ("months_from_law", "SMALLINT"),
        ("acs_year", "SMALLINT"),
        ("log_median_income", "DOUBLE PRECISION"),
        ("pct_bachelors_plus", "DOUBLE PRECISION"),
        ("pct_renter", "DOUBLE PRECISION"),
        ("pct_vacant", "DOUBLE PRECISION"),
        ("log_population", "DOUBLE PRECISION"),
    ],
}

# Composite primary keys (single-column ones are declared inline above)
PRIMARY_KEYS = {
    "neighbourhoods": ["neighbourhood", "borough"],
    "zillow_rent_monthly": ["zip", "date"],
    "census_acs": ["zip", "acs_year"],
    "airbnb_zip_snapshots": ["zip", "snapshot_year"],
    "airbnb_concentration": ["zip", "snapshot_year"],
    "rent_panel": ["zip", "date"],
}

INDEXES = [
    "CREATE INDEX ON zcta (borough)",
    "CREATE INDEX ON listings (latitude, longitude)",
    "CREATE INDEX ON listings (zip)",
    "CREATE INDEX ON listings (borough)",
    "CREATE INDEX ON listings (room_type)",
    "CREATE INDEX ON listings (host_id)",
    "CREATE INDEX ON listings_2019 (latitude, longitude)",
    "CREATE INDEX ON listings_2019 (zip)",
    "CREATE INDEX ON listings_2019 (room_type)",
    "CREATE INDEX ON reviews (listing_id)",
    "CREATE INDEX ON reviews (date)",
    "CREATE INDEX ON zillow_rent_monthly (date)",
    "CREATE INDEX ON census_acs (acs_year)",
    "CREATE INDEX ON rent_panel (date)",
]

# Load order respects foreign keys
LOAD_ORDER = ["zcta", "neighbourhoods", "listings", "listings_2019", "reviews",
              "zillow_rent_monthly", "census_acs", "airbnb_zip_snapshots",
              "airbnb_concentration", "rent_panel"]


def create_table_sql(name: str) -> str:
    cols = [f"    {c} {t}" for c, t in TABLES[name]]
    if name in PRIMARY_KEYS:
        cols.append(f"    PRIMARY KEY ({', '.join(PRIMARY_KEYS[name])})")
    return f"CREATE TABLE {name} (\n" + ",\n".join(cols) + "\n)"


# ---------------------------------------------------------------- sources
# Each source yields DataFrames (chunks) with exactly the table's columns.

def to_geojson(geoms: gpd.GeoSeries) -> pd.Series:
    """Geometry as a GeoJSON string (WGS84 lon/lat), stored in a JSONB column."""
    return geoms.map(lambda g: json.dumps(mapping(g)))


def src_zcta():
    z = gpd.read_file(CLEAN / "nyc_zcta.geojson").to_crs("EPSG:4326")
    z["geojson"] = to_geojson(z.geometry)
    yield pd.DataFrame(z.drop(columns="geometry"))


def src_neighbourhoods():
    n = gpd.read_file(CLEAN / "neighbourhoods_clean.geojson").to_crs("EPSG:4326")
    n = n.rename(columns={"neighbourhood_group": "borough"})
    n["geojson"] = to_geojson(n.geometry)
    yield pd.DataFrame(n.drop(columns="geometry"))


def zip_map(year: int) -> pd.Series:
    m = pd.read_csv(CLEAN / "airbnb_listing_zip.csv", dtype={"zip": str})
    return m[m["snapshot_year"] == year].set_index("id")["zip"]


def src_listings():
    l = pd.read_csv(CLEAN / "listings_clean.csv", low_memory=False)
    l["zip"] = l["id"].map(zip_map(2026))
    yield l


def src_listings_2019():
    l = pd.read_csv(RAW / "AB_NYC_2019.csv").drop_duplicates("id")
    l = l.rename(columns={"neighbourhood_group": "borough"})
    l.loc[l["price"] <= 0, "price"] = pd.NA
    l["zip"] = l["id"].map(zip_map(2019))
    yield l


def src_csv(filename: str):
    def gen():
        yield from pd.read_csv(CLEAN / filename, dtype={"zip": str},
                               chunksize=CHUNK_ROWS, low_memory=False)
    return gen


SOURCES = {
    "zcta": src_zcta,
    "neighbourhoods": src_neighbourhoods,
    "listings": src_listings,
    "listings_2019": src_listings_2019,
    "reviews": src_csv("reviews_clean.csv"),
    "zillow_rent_monthly": src_csv("zillow_rent_monthly.csv"),
    "census_acs": src_csv("census_acs_zcta.csv"),
    "airbnb_zip_snapshots": src_csv("airbnb_zip_snapshots.csv"),
    "airbnb_concentration": src_csv("airbnb_concentration.csv"),
    "rent_panel": src_csv("rent_panel.csv"),
}


def prepare(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Select the table's columns in order and coerce types so that COPY
    accepts them (e.g. 30.0 -> 30 for integer columns, NaN -> NULL)."""
    cols = TABLES[table]
    missing = [c for c, _ in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{table}: source is missing columns {missing}")
    out = df[[c for c, _ in cols]].copy()
    for c, t in cols:
        base = t.split()[0].upper()
        if base in ("INTEGER", "BIGINT", "SMALLINT"):
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
        elif base == "BOOLEAN":
            out[c] = out[c].map({True: "t", False: "f", "True": "t", "False": "f",
                                 "t": "t", "f": "f"})
        elif base == "DATE":
            out[c] = pd.to_datetime(out[c], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def to_csv_buffer(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    return buf.getvalue()


# ---------------------------------------------------------------- loading

class DryRun:
    def execute(self, sql: str) -> None:
        print(sql.rstrip() + ";\n")

    def copy(self, table: str, chunks) -> int:
        n = 0
        for df in chunks:
            to_csv_buffer(df)  # exercise the full serialisation path
            n += len(df)
        return n


class Postgres:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(sql)

    def copy(self, table: str, chunks) -> int:
        cols = ", ".join(c for c, _ in TABLES[table])
        n = 0
        with self.conn.cursor() as cur:
            with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv)") as cp:
                for df in chunks:
                    cp.write(to_csv_buffer(df))
                    n += len(df)
        return n


def connect():
    import psycopg

    dbname = os.environ.get("PGDATABASE", "cs439")
    base = dict(host=os.environ.get("PGHOST", "localhost"),
                port=os.environ.get("PGPORT", "5432"),
                user=os.environ.get("PGUSER", "postgres"))
    if "PGPASSWORD" not in os.environ:
        sys.exit("Set PGPASSWORD (and PGUSER if not 'postgres') before running.")

    # Create the database if it doesn't exist yet
    with psycopg.connect(dbname="postgres", autocommit=True, **base) as admin:
        exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = %s",
                               (dbname,)).fetchone()
        if not exists:
            admin.execute(f'CREATE DATABASE "{dbname}"')
            print(f"[db] created database {dbname}")
    return psycopg.connect(dbname=dbname, **base)


def build(db) -> None:
    for name in reversed(LOAD_ORDER):
        db.execute(f"DROP TABLE IF EXISTS {name} CASCADE")
    for name in LOAD_ORDER:
        db.execute(create_table_sql(name))

    for name in LOAD_ORDER:
        chunks = (prepare(df, name) for df in SOURCES[name]())
        n = db.copy(name, chunks)
        print(f"[load] {name:<22} {n:>10,} rows")

    for sql in INDEXES:
        db.execute(sql)
    for name in LOAD_ORDER:
        db.execute(f"ANALYZE {name}")


def check(conn) -> None:
    """Sanity check: every listing has a ZIP, and the ZIP's borough matches
    the borough Airbnb recorded (expect ~99.9%; Marble Hill is legally
    Manhattan but uses a Bronx ZIP)."""
    row = conn.execute("""
        SELECT count(*) AS listings,
               count(l.zip) AS with_zip,
               count(*) FILTER (WHERE z.borough = l.borough) AS borough_match
        FROM listings l LEFT JOIN zcta z ON z.zip = l.zip
    """).fetchone()
    print(f"[check] listings: {row[0]:,}; with a ZIP: {row[1]:,}; "
          f"ZIP borough matches Airbnb borough: {row[2]:,}")


DB_INPUTS = [
    "nyc_zcta.geojson",
    "neighbourhoods_clean.geojson",
    "listings_clean.csv",
    "reviews_clean.csv",
    "airbnb_listing_zip.csv",
    "airbnb_zip_snapshots.csv",
    "airbnb_concentration.csv",
    "zillow_rent_monthly.csv",
    "census_acs_zcta.csv",
    "rent_panel.csv",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true",
                    help="run all data steps and print SQL without connecting")
    args = ap.parse_args()
    require(*(CLEAN / f for f in DB_INPUTS), RAW / "AB_NYC_2019.csv")

    if args.dry_run:
        build(DryRun())
        print("[dry-run] done; nothing was written")
        return

    with connect() as conn:
        build(Postgres(conn))
        conn.commit()
        check(conn)
    print("[db] build complete")


if __name__ == "__main__":
    main()
