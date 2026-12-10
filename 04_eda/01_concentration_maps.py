"""
Step 4.1 (EDA): map Airbnb concentration by ZIP code before and after Local
Law 18 (July 2019 vs Sept 2026 snapshots).

Inputs (made by steps 1.2 and 3.2):
    data/clean/nyc_zcta.geojson
    data/clean/airbnb_concentration.csv
Writes: figures/airbnb_concentration_maps.png

Usage:
    python 04_eda/01_concentration_maps.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, FIGURES, MPLCONFIG, require  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
NO_DATA = "#efefef"
MAP_BINS = [0, 1, 2, 5, 10, 20, np.inf]
MAP_LABELS = ["< 1", "1–2", "2–5", "5–10", "10–20", "20 +"]
MAP_COLORS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]


def plot_maps(path: Path) -> None:
    zcta = gpd.read_file(CLEAN / "nyc_zcta.geojson").to_crs("EPSG:2263")
    conc = pd.read_csv(CLEAN / "airbnb_concentration.csv", dtype={"zip": str})

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    titles = {2019: "July 2019 (before Local Law 18)", 2026: "Sept 2026 (after Local Law 18)"}
    for ax, year in zip(axes, (2019, 2026)):
        g = zcta.merge(conc[conc["snapshot_year"] == year], on="zip", how="left")
        v = g["entire_home_per_1k_units"]
        g["bin"] = pd.cut(v, MAP_BINS, labels=False, right=False)
        g[g["bin"].isna()].plot(ax=ax, color=NO_DATA, edgecolor="white", linewidth=0.3)
        for i, color in enumerate(MAP_COLORS):
            sub = g[g["bin"] == i]
            if len(sub):
                sub.plot(ax=ax, color=color, edgecolor="white", linewidth=0.3)
        total = int(g["n_entire_home"].sum())
        ax.set_title(titles[year], fontsize=12, color=TEXT, loc="left")
        ax.text(0.0, -0.02, f"{total:,} entire-home listings", transform=ax.transAxes,
                fontsize=9, color=TEXT_2, va="top")
        ax.set_axis_off()

    handles = [Patch(facecolor=c, label=l) for c, l in zip(MAP_COLORS, MAP_LABELS)]
    handles.append(Patch(facecolor=NO_DATA, edgecolor="#cccccc",
                         label="Few residents (< 1,000)"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9,
               title="Entire-home Airbnb listings per 1,000 housing units",
               title_fontsize=10, labelcolor=TEXT)
    fig.suptitle("Airbnb concentration by ZIP code, before and after Local Law 18",
                 fontsize=14, color=TEXT, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    require(CLEAN / "nyc_zcta.geojson", CLEAN / "airbnb_concentration.csv")
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "airbnb_concentration_maps.png"
    plot_maps(out)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
