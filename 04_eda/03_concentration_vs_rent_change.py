"""
Step 4.3 (EDA): each ZIP's pre-law Airbnb concentration against its rent change
since Local Law 18, with an OLS fitted line and 95% confidence band.

    x: entire-home Airbnb listings per 1,000 housing units, July 2019 snapshot
       (conc_pre in the rent analysis). ZIPs flagged low_population have no
       ratio and are left out.
    y: % change in Zillow rent from Aug 2023 (the month before the law) to the
       latest month, for ZIPs with rent in both months.

This is a raw two-variable association: no fixed effects or controls. The
models in 05_modeling/01_rent_analysis.py are the formal test.

Inputs (made by steps 2.2 and 3.2):
    data/clean/zillow_rent_monthly.csv
    data/clean/airbnb_concentration.csv
Writes: figures/concentration_vs_rent_change.png
        results/concentration_vs_rent_change.csv  (one row per ZIP)

Usage:
    python 04_eda/03_concentration_vs_rent_change.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, FIGURES, MPLCONFIG, RESULTS, require  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

ZILLOW = CLEAN / "zillow_rent_monthly.csv"
CONC = CLEAN / "airbnb_concentration.csv"
BASE_MONTH = pd.Timestamp("2023-08-31")     # last month before Local Law 18
N_LABELS = 3                                # label the most concentrated ZIPs

# Same borough colours as 02_borough_rent_trends.py
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
COLORS = dict(zip(BOROUGHS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
AXIS = "#cccccc"


def build() -> tuple[pd.DataFrame, pd.Timestamp]:
    z = pd.read_csv(ZILLOW, dtype={"zip": str}, parse_dates=["date"])
    end = z["date"].max()
    rent = z[z["date"].isin([BASE_MONTH, end])].pivot(index="zip", columns="date",
                                                       values="rent")
    rent = rent.dropna()
    change = ((rent[end] / rent[BASE_MONTH] - 1) * 100).rename("rent_change_pct")

    c = pd.read_csv(CONC, dtype={"zip": str})
    pre = (c[c["snapshot_year"] == 2019]
           .set_index("zip")[["borough", "entire_home_per_1k_units", "n_entire_home"]]
           .rename(columns={"entire_home_per_1k_units": "conc_pre"}))

    df = pre.join(change, how="inner").dropna(subset=["conc_pre"]).reset_index()
    df["rent_base"] = df["zip"].map(rent[BASE_MONTH])
    df["rent_end"] = df["zip"].map(rent[end])
    return df, end


def fit_line(x: np.ndarray, y: np.ndarray):
    """OLS fit, plus x-grid, fitted values and the 95% CI for the mean."""
    fit = stats.linregress(x, y)
    n = len(x)
    grid = np.linspace(0, x.max(), 200)
    yhat = fit.intercept + fit.slope * grid
    resid = y - (fit.intercept + fit.slope * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    t = stats.t.ppf(0.975, n - 2)
    return fit, grid, yhat, yhat - t * se, yhat + t * se


def plot(df: pd.DataFrame, end: pd.Timestamp, path: Path):
    x, y = df["conc_pre"].to_numpy(), df["rent_change_pct"].to_numpy()
    fit, grid, yhat, lo, hi = fit_line(x, y)

    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.fill_between(grid, lo, hi, color=TEXT_2, alpha=0.12, linewidth=0)
    ax.plot(grid, yhat, color=TEXT, linewidth=2, zorder=3)
    for b in BOROUGHS:
        s = df[df["borough"] == b]
        if len(s):
            ax.scatter(s["conc_pre"], s["rent_change_pct"], s=48, color=COLORS[b],
                       edgecolor="white", linewidth=1.2, zorder=4,
                       label=f"{b} ({len(s)})")

    for _, r in df.nlargest(N_LABELS, "conc_pre").iterrows():
        ax.annotate(r["zip"], (r["conc_pre"], r["rent_change_pct"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8.5, color=TEXT_2)

    ax.annotate(f"Fitted line: {fit.slope:+.2f} pp per 1 more listing per 1,000 units\n"
                f"r = {fit.rvalue:.2f}, p = {fit.pvalue:.3f}, n = {len(df)} ZIPs",
                (0.98, 0.68), xycoords="axes fraction", ha="right", va="top",
                fontsize=9, color=TEXT)

    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    ax.set_xlabel("Entire-home Airbnb listings per 1,000 housing units, July 2019",
                  color=TEXT, fontsize=10)
    ax.set_ylabel(f"Rent change, Aug 2023 to {end:%b %Y}", color=TEXT, fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right",
              title="Borough (ZIPs)", title_fontsize=9)
    ax.set_title("Did rents grow less after Local Law 18 where Airbnb was more concentrated?",
                 fontsize=13, color=TEXT, loc="left")
    ax.text(0, -0.14, "Each dot is a ZIP code. Line: OLS fit with 95% confidence band. "
            "Raw association, no controls; see the rent analysis for the formal test.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return fit


def main():
    require(ZILLOW, CONC)
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    df, end = build()
    df.sort_values("conc_pre", ascending=False).to_csv(
        RESULTS / "concentration_vs_rent_change.csv", index=False)
    fit = plot(df, end, FIGURES / "concentration_vs_rent_change.png")

    print(f"[scatter] {len(df)} ZIPs; rent change Aug 2023 -> {end:%b %Y}")
    print(f"[scatter] slope {fit.slope:+.3f} pp per listing per 1,000 units "
          f"(SE {fit.stderr:.3f}), r = {fit.rvalue:.2f}, p = {fit.pvalue:.3f}")
    print(f"Written: {FIGURES / 'concentration_vs_rent_change.png'}, "
          f"{RESULTS / 'concentration_vs_rent_change.csv'}")


if __name__ == "__main__":
    main()
