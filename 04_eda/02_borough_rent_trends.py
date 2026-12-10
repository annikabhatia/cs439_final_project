"""
Step 4.2 (EDA): rent trends by borough, before and after Local Law 18.

Zillow adds ZIP codes over time (the Bronx goes from 5 ZIPs in 2019 to 21 in
2026), so a plain borough average would jump whenever ZIPs enter. Each panel
therefore uses a fixed set of ZIPs: those with rent data in every month of the
panel's window.

    Left : median ZIP rent by borough, Jan 2019 onward. Staten Island has no
           Zillow data before 2022, so it is not in this panel.
    Right: median % change in rent since Aug 2023 (the month before the law),
           Jan 2022 onward, the same window as the rent analysis.

Input (made by step 2.2): data/clean/zillow_rent_monthly.csv
Writes: figures/borough_rent_trends.png
        results/borough_rent_trends.csv  (the plotted values)

Usage:
    python 04_eda/02_borough_rent_trends.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, FIGURES, MPLCONFIG, RESULTS, require  

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import matplotlib 

matplotlib.use("Agg")
import matplotlib.dates as mdates 
import matplotlib.pyplot as plt  
import pandas as pd  
from matplotlib.ticker import FuncFormatter  

ZILLOW = CLEAN / "zillow_rent_monthly.csv"
LEVEL_START = pd.Timestamp("2019-01-01")
CHANGE_START = pd.Timestamp("2022-01-01")
BASE_MONTH = pd.Timestamp("2023-08-31")     # last month before Local Law 18
LAW_DATE = pd.Timestamp("2023-09-05")

BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
COLORS = dict(zip(BOROUGHS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
AXIS = "#cccccc"


def balanced(z: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Rows from `start` on, for ZIPs with rent in every month of that window."""
    w = z[z["date"] >= start]
    n_months = w["date"].nunique()
    full = w.groupby("zip")["rent"].count() == n_months
    return w[w["zip"].isin(full[full].index)]


def level_series(z: pd.DataFrame) -> pd.DataFrame:
    w = balanced(z, LEVEL_START)
    out = (w.groupby(["borough", "date"])
             .agg(value=("rent", "median"), n_zips=("zip", "nunique"))
             .reset_index())
    out["panel"] = "median_rent"
    return out


def change_series(z: pd.DataFrame) -> pd.DataFrame:
    w = balanced(z, CHANGE_START).copy()
    base = w.loc[w["date"] == BASE_MONTH].set_index("zip")["rent"]
    w["pct_change"] = (w["rent"] / w["zip"].map(base) - 1) * 100
    out = (w.groupby(["borough", "date"])
             .agg(value=("pct_change", "median"), n_zips=("zip", "nunique"))
             .reset_index())
    out["panel"] = "pct_change_since_aug_2023"
    return out


def end_labels(ax, ends: list[tuple[float, str, int]]) -> None:
    """Label each line at its right end, nudging labels apart so none overlap."""
    lo, hi = ax.get_ylim()
    min_gap = 0.055 * (hi - lo)   
    ends = sorted(ends)
    ys = [y for y, _, _ in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    x = ax.get_xlim()[1]
    for (_, name, n), y in zip(ends, ys):
        ax.annotate(f"{name} ({n})", (x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=11.5, color=TEXT, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.axvline(LAW_DATE, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(LAW_DATE, 1.0, " Local Law 18", transform=ax.get_xaxis_transform(),
            color=TEXT_2, fontsize=8.5, va="top")


def plot(levels: pd.DataFrame, changes: pd.DataFrame, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6))

    for ax, data in ((ax1, levels), (ax2, changes)):
        ends = []
        for b in BOROUGHS:
            s = data[data["borough"] == b]
            if s.empty:
                continue
            ax.plot(s["date"], s["value"], color=COLORS[b], linewidth=2, label=b)
            ends.append((s["value"].iloc[-1], b, int(s["n_zips"].iloc[-1])))
        first = data["date"].min()
        ax.set_xlim(pd.Timestamp(first.year, 1, 1), data["date"].max())
        end_labels(ax, ends)

    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    style(ax1, "Median ZIP rent by borough")
    ax2.axhline(0, color=TEXT_2, linewidth=1)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    style(ax2, "Rent change since Aug 2023, the month before the law")

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.suptitle("NYC rents by borough (Zillow Observed Rent Index)",
                 fontsize=14, color=TEXT, x=0.02, ha="left")
    fig.text(0.02, 0.075,
             "Each line uses only ZIPs with Zillow data in every month shown (count in "
             "brackets). Staten Island has no data before 2022.",
             fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.1, 0.97, 0.95), w_pad=6)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    require(ZILLOW)
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    z = pd.read_csv(ZILLOW, dtype={"zip": str}, parse_dates=["date"])
    levels, changes = level_series(z), change_series(z)

    table = pd.concat([levels, changes])[["panel", "borough", "date", "value", "n_zips"]]
    table.to_csv(RESULTS / "borough_rent_trends.csv", index=False)
    plot(levels, changes, FIGURES / "borough_rent_trends.png")

    last = changes["date"].max()
    print(f"[boroughs] rent change Aug 2023 -> {last:%b %Y} (median ZIP):")
    for b in BOROUGHS:
        r = changes[(changes["borough"] == b) & (changes["date"] == last)]
        if len(r):
            print(f"  {b:<14} {r['value'].iloc[0]:+5.1f}%  ({int(r['n_zips'].iloc[0])} ZIPs)")
    print(f"Written: {FIGURES / 'borough_rent_trends.png'}, "
          f"{RESULTS / 'borough_rent_trends.csv'}")


if __name__ == "__main__":
    main()
