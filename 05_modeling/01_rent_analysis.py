"""
Rent analysis: does Airbnb concentration affect rents, and what happened to
rents when NYC's Local Law 18 (Sept 2023) removed most short-term rentals?

Sample: Zillow ZIP x month panel from Jan 2022 onward, ZIPs observed both
before and after the law. Outcome: log Zillow rent (ZORI). All models have ZIP
and month fixed effects; standard errors are clustered by ZIP.

Concentration = entire-home Airbnb listings per 1,000 housing units.
    conc_pre  : 2019 snapshot (before the law)
    conc_post : 2026 snapshot (after the law)
    conc      : conc_pre before Sept 2023, conc_post from Sept 2023

Models
    (1) Panel          log_rent ~ conc                       + FE
    (2) Panel          log_rent ~ conc + ACS controls        + FE
    (3) DiD            log_rent ~ conc_pre x post + controls + FE
    (4) DiD, binary    high concentration (top third) x post
    (5) DiD, balanced  (3) on ZIPs observed every month
    (6) Placebo        (3) with a fake law date of Sept 2022, pre-law data only
    (7) DiD            (3) on seasonally adjusted log rent
    (8) DiD            (3) plus a concentration-specific linear trend
Robustness: 2022-23 baseline (the 2019 snapshot is four years before the law)
    conc_rev : entire-home reviews per 1,000 housing units, Sept 2022 - Aug 2023,
               standardised (step 3.4). Survivor-biased: see that script.
    (9)  DiD           log_rent ~ conc_rev x post + controls + FE
    (10) Placebo       (9) with the fake Sept 2022 law date
Event study: standardised pre-law concentration x each month, relative to Aug
2023, for conc_pre and for conc_rev; the pre-trend check is a joint Wald test
that all pre-law coefficients are 0.

Step 5.1. Inputs: data/clean/rent_panel.csv (step 3.2),
                  data/clean/airbnb_zip_prelaw_reviews.csv (step 3.4)
Writes: results/rent_regressions.csv, results/rent_regressions.txt,
        results/event_study.csv, figures/event_study_rent.png,
        figures/event_study_baselines.png
(The concentration maps are in 04_eda/01_concentration_maps.py.)

Usage:
    python 05_modeling/01_rent_analysis.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, FIGURES, MPLCONFIG, RESULTS, require  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats

FIG_DIR = FIGURES

START = pd.Timestamp("2022-01-01")          # panel limited to 2022 onward
LAW_MONTH = pd.Timestamp("2023-09-30")      # first month after Local Law 18
PLACEBO_MONTH = pd.Timestamp("2022-09-30")  # fake law date, one year earlier
REF_MONTH = -1                              # event-study reference: Aug 2023

CONTROLS = ["log_median_income", "pct_bachelors_plus", "pct_renter", "log_population"]

# Chart styling (sequential blue ramp, text inks)
BLUE = "#257de0"      # categorical slot 1
ORANGE = "#f47230"    # categorical slot 2
AQUA = "#00b894"      # categorical slot 3
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


# ---------------------------------------------------------------- data

def load_sample() -> pd.DataFrame:
    p = pd.read_csv(CLEAN / "rent_panel.csv", dtype={"zip": str}, parse_dates=["date"])
    p = p[p["date"] >= START]
    p = p.dropna(subset=["log_rent", "conc_pre", "conc_post", *CONTROLS])

    # DiD needs each ZIP observed both before and after the law
    has = p.groupby("zip")["post"].agg(["min", "max"])
    keep = has.index[(has["min"] == 0) & (has["max"] == 1)]
    dropped = p["zip"].nunique() - len(keep)
    p = p[p["zip"].isin(keep)].copy()

    rev = pd.read_csv(CLEAN / "airbnb_zip_prelaw_reviews.csv", dtype={"zip": str})
    p["conc_rev"] = p["zip"].map(rev.set_index("zip")["reviews_per_1k_units"])

    n_months = p["date"].nunique()
    p["balanced"] = p.groupby("zip")["date"].transform("size") == n_months

    zips = p.groupby("zip")["conc_pre"].first()
    p["conc_pre_sd"] = (p["conc_pre"] - zips.mean()) / zips.std()
    p["high_pre"] = (p["conc_pre"] >= zips.quantile(2 / 3)).astype(int)
    zr = p.groupby("zip")["conc_rev"].first()
    p["conc_rev_sd"] = (p["conc_rev"] - zr.mean()) / zr.std()

    print(f"[sample] {len(p):,} ZIP-months, {p['zip'].nunique()} ZIPs "
          f"({p.loc[p['balanced'], 'zip'].nunique()} balanced), "
          f"{p['date'].min():%Y-%m} to {p['date'].max():%Y-%m}; "
          f"dropped {dropped} ZIPs not observed both before and after the law")
    print(f"[sample] conc_pre: mean {zips.mean():.1f}, SD {zips.std():.1f}, "
          f"top-third cutoff {zips.quantile(2 / 3):.1f} entire homes per 1,000 units")
    print(f"[sample] conc_rev (Sept 2022 - Aug 2023 reviews): {zr.notna().sum()} ZIPs, "
          f"mean {zr.mean():.1f}, SD {zr.std():.1f} reviews per 1,000 units; "
          f"correlation with conc_pre {zips.corr(zr):.2f}")
    return p


# ---------------------------------------------------------------- models

def fit(df: pd.DataFrame, terms: list[str], outcome: str = "log_rent"):
    d = df.set_index(["zip", "date"])
    formula = f"{outcome} ~ " + " + ".join(terms) + " + EntityEffects + TimeEffects"
    return PanelOLS.from_formula(formula, data=d, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True)


def tidy(res, model: str, key_terms: list[str]) -> pd.DataFrame:
    ci = res.conf_int()
    rows = []
    for t in res.params.index:
        rows.append({
            "model": model, "term": t, "key": t in key_terms,
            "coef": res.params[t], "se": res.std_errors[t], "p_value": res.pvalues[t],
            "ci_low": ci.loc[t, "lower"], "ci_high": ci.loc[t, "upper"],
            "n_obs": int(res.nobs), "n_zips": int(res.entity_info["total"]),
            "r2_within": res.rsquared_within,
        })
    return pd.DataFrame(rows)


def run_models(p: pd.DataFrame) -> pd.DataFrame:
    months = (p["date"].dt.year - START.year) * 12 + p["date"].dt.month - START.month
    p = p.assign(conc_x_post=p["conc_pre"] * p["post"],
                 high_x_post=p["high_pre"] * p["post"],
                 # concentration-specific linear time trend (robustness)
                 conc_x_trend=p["conc_pre"] * months / 12,
                 rev_x_post=p["conc_rev_sd"] * p["post"])

    pre = p[p["date"] < LAW_MONTH].copy()
    pre["placebo_post"] = (pre["date"] >= PLACEBO_MONTH).astype(int)
    pre["conc_x_placebo"] = pre["conc_pre"] * pre["placebo_post"]
    pre["rev_x_placebo"] = pre["conc_rev_sd"] * pre["placebo_post"]

    did = ["conc_x_post", *CONTROLS]
    specs = [
        ("(1) Panel", p, ["conc"], "log_rent"),
        ("(2) Panel + controls", p, ["conc", *CONTROLS], "log_rent"),
        ("(3) DiD", p, did, "log_rent"),
        ("(4) DiD, binary", p, ["high_x_post", *CONTROLS], "log_rent"),
        ("(5) DiD, balanced", p[p["balanced"]], did, "log_rent"),
        ("(6) Placebo, Sept 2022", pre, ["conc_x_placebo", *CONTROLS], "log_rent"),
        ("(7) DiD, seasonally adj.", p, did, "log_rent_sa"),
        ("(8) DiD + conc. trend", p, ["conc_x_post", "conc_x_trend", *CONTROLS], "log_rent"),
        ("(9) DiD, 2022-23 reviews", p, ["rev_x_post", *CONTROLS], "log_rent"),
        ("(10) Placebo, 2022-23 rev.", pre, ["rev_x_placebo", *CONTROLS], "log_rent"),
    ]
    key = ["conc", "conc_x_post", "high_x_post", "conc_x_placebo", "conc_x_trend",
           "rev_x_post", "rev_x_placebo"]
    out = pd.concat([tidy(fit(df, terms, y), name, key) for name, df, terms, y in specs],
                    ignore_index=True)
    return out


def event_study(p: pd.DataFrame, outcome: str = "log_rent",
                treat: str = "conc_pre_sd") -> tuple[pd.DataFrame, dict]:
    p = p.copy()
    months = sorted(m for m in p["months_from_law"].unique() if m != REF_MONTH)
    names = {}
    for m in months:
        name = f"ev_m{-m}" if m < 0 else f"ev_p{m}"
        p[name] = p[treat] * (p["months_from_law"] == m)
        names[name] = m
    res = fit(p, [*names, *CONTROLS], outcome)

    ci = res.conf_int()
    es = pd.DataFrame({
        "months_from_law": list(names.values()),
        "coef": res.params[list(names)].values,
        "se": res.std_errors[list(names)].values,
        "ci_low": ci.loc[list(names), "lower"].values,
        "ci_high": ci.loc[list(names), "upper"].values,
    })
    ref = pd.DataFrame([{"months_from_law": REF_MONTH, "coef": 0.0, "se": 0.0,
                         "ci_low": 0.0, "ci_high": 0.0}])
    es = pd.concat([es, ref]).sort_values("months_from_law").reset_index(drop=True)
    es.insert(0, "outcome", outcome)
    es.insert(1, "treatment", treat)
    es["date"] = es["months_from_law"].map(lambda m: LAW_MONTH + pd.offsets.MonthEnd(m))

    # Pre-trend check: joint Wald test that every pre-law coefficient is 0,
    # using the ZIP-clustered covariance matrix
    pre_names = [n for n, m in names.items() if m < REF_MONTH]
    b = res.params[pre_names].values
    V = res.cov.loc[pre_names, pre_names].values
    wald = float(b @ np.linalg.solve(V, b))
    k = len(pre_names)
    g = int(res.entity_info["total"])
    f_stat = wald / k
    test = {
        "n_pre_coefficients": k,
        "wald_chi2": wald,
        "p_chi2": float(stats.chi2.sf(wald, k)),
        # Small-sample version: F(k, G-1) with G clusters
        "f_stat": f_stat,
        "p_f": float(stats.f.sf(f_stat, k, g - 1)),
    }
    return es, test


# ---------------------------------------------------------------- reporting

def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def baseline_section(reg: pd.DataFrame, studies: dict, p: pd.DataFrame) -> list[str]:
    """Report lines for the 2022-23 review-based baseline (robustness)."""
    sd = p.groupby("zip")["conc_pre"].first().std()
    zips = p.groupby("zip")[["conc_pre", "conc_rev"]].first()

    def row(model, term, scale):
        r = reg[(reg["model"] == model) & (reg["term"] == term)].iloc[0]
        return (f"{r['coef'] * scale * 100:+.2f}% (95% CI {r['ci_low'] * scale * 100:+.2f}% "
                f"to {r['ci_high'] * scale * 100:+.2f}%), {fmt_p(r['p_value'])}")

    _, t19 = studies["log_rent"]
    _, t23 = studies["log_rent, 2022-23 rev."]
    return [
        "Robustness: 2022-23 baseline instead of the 2019 snapshot",
        "  conc_rev = entire-home reviews per 1,000 housing units, Sept 2022 - Aug 2023.",
        f"  Correlation with the 2019 measure across ZIPs: "
        f"{zips['conc_pre'].corr(zips['conc_rev']):.2f} (rank "
        f"{zips['conc_pre'].corr(zips['conc_rev'], method='spearman'):.2f}).",
        "  Per 1 SD of each pre-law measure, rent change after Local Law 18:",
        f"    2019 listings     (3) DiD:     {row('(3) DiD', 'conc_x_post', sd)}",
        f"    2022-23 reviews   (9) DiD:     {row('(9) DiD, 2022-23 reviews', 'rev_x_post', 1)}",
        f"    2019 listings     (6) placebo: {row('(6) Placebo, Sept 2022', 'conc_x_placebo', sd)}",
        f"    2022-23 reviews  (10) placebo: {row('(10) Placebo, 2022-23 rev.', 'rev_x_placebo', 1)}",
        f"  Pre-trend F test: 2019 measure F = {t19['f_stat']:.2f} ({fmt_p(t19['p_f'])}); "
        f"2022-23 measure F = {t23['f_stat']:.2f} ({fmt_p(t23['p_f'])}).",
        "  CAVEAT: reviews come from the 2026 scrape, so listings removed by the law are",
        "  missing. The measure undercounts pre-law activity most where the law bit",
        "  hardest. In 2019, survivor-only reviews ranked ZIPs with rank correlation",
        "  ~0.8 against the full snapshot (results/review_measure_validation.csv).",
    ]


def write_report(reg: pd.DataFrame, studies: dict, p: pd.DataFrame) -> str:
    sd = p.groupby("zip")["conc_pre"].first().std()
    lines = [
        "Rent analysis: log Zillow rent on Airbnb concentration",
        f"Sample: {p['date'].min():%b %Y} to {p['date'].max():%b %Y}, "
        f"{p['zip'].nunique()} ZIPs. ZIP and month fixed effects in every model; "
        "SEs clustered by ZIP.",
        "Concentration = entire-home listings per 1,000 housing units. "
        "Coefficients are on log rent (x100 ~ % change).",
        f"Controls: {', '.join(CONTROLS)} (5-year ACS).",
        "",
        f"{'Model':<28}{'Term':<16}{'Coef':>10}{'SE':>10}{'p':>8}  {'N':>6}{'ZIPs':>6}",
        "-" * 84,
    ]
    for _, r in reg[reg["key"]].iterrows():
        lines.append(f"{r['model']:<28}{r['term']:<16}{r['coef']:>10.5f}{r['se']:>10.5f}"
                     f"{r['p_value']:>8.3f}{stars(r['p_value']):<3}{r['n_obs']:>6}{r['n_zips']:>6}")

    def per_sd(model):
        r = reg[(reg["model"] == model) & (reg["term"] == "conc_x_post")].iloc[0]
        return (f"{r['coef'] * sd * 100:+.2f}% (95% CI {r['ci_low'] * sd * 100:+.2f}% "
                f"to {r['ci_high'] * sd * 100:+.2f}%)")

    lines += [
        "",
        f"Per 1 SD of pre-law concentration ({sd:.1f} entire homes per 1,000 units), "
        "rent change after Local Law 18 relative to other ZIPs:",
        f"  (3) DiD:                    {per_sd('(3) DiD')}",
        f"  (7) seasonally adjusted:    {per_sd('(7) DiD, seasonally adj.')}",
        f"  (8) with concentration trend: {per_sd('(8) DiD + conc. trend')}",
        "",
        *baseline_section(reg, studies, p),
        "",
        "Pre-trend check (event study, all pre-law months jointly = 0):",
    ]
    for outcome, (_, test) in studies.items():
        lines.append(
            f"  {outcome:<24} {test['n_pre_coefficients']} coefficients, "
            f"Wald chi2 = {test['wald_chi2']:.2f} (p = {test['p_chi2']:.3f}); "
            f"F = {test['f_stat']:.2f} (p = {test['p_f']:.3f})")
    lines += [
        "  A small p-value means high- and low-concentration ZIPs were already on "
        "different rent paths before the law,",
        "  so the DiD estimates should not be read as the causal effect of the law.",
        "",
        "Event study coefficients (per 1 SD of pre-law concentration, x100 = %):",
        f"  {'month':<8}{'rel':>4}  " + "".join(f"{o:>32}" for o in studies),
    ]
    tables = [es.set_index("months_from_law") for es, _ in studies.values()]
    for m in tables[0].index:
        row = f"  {tables[0].loc[m, 'date']:%Y-%m}  {m:>4}  "
        for t in tables:
            r = t.loc[m]
            row += (f"{r['coef'] * 100:+8.3f}% [{r['ci_low'] * 100:+7.3f},"
                    f" {r['ci_high'] * 100:+7.3f}]")
        lines.append(row)
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

def plot_event_study(studies: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    series = [("log_rent", "Zillow rent", BLUE), ("log_rent_sa", "Seasonally adjusted", ORANGE)]
    for outcome, label, color in series:
        es, test = studies[outcome]
        x = es["date"]
        ax.fill_between(x, es["ci_low"] * 100, es["ci_high"] * 100, color=color,
                        alpha=0.15, linewidth=0)
        ax.plot(x, es["coef"] * 100, color=color, linewidth=2, marker="o", markersize=3.5,
                label=f"{label} (pre-trend test {fmt_p(test['p_f'])})")
        ax.annotate(label, (x.iloc[-1], es["coef"].iloc[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    law = pd.Timestamp("2023-09-05")
    ax.axvline(law, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(law, ax.get_ylim()[1], "  Local Law 18 enforced (Sept 2023)",
            color=TEXT_2, fontsize=9, va="top")

    ax.set_ylabel("Effect on rent per 1 SD of pre-law\nAirbnb concentration (%)",
                  color=TEXT, fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92),
              labelcolor=TEXT)
    ax.set_title("Event study: rent in high- vs low-Airbnb ZIPs around Local Law 18",
                 fontsize=13, color=TEXT, loc="left")
    ax.text(0, -0.13, "Reference month: Aug 2023. ZIP and month fixed effects, ACS controls. "
            "Shaded: 95% CI, SEs clustered by ZIP.\n"
            "Pre-trend test: all pre-law months jointly = 0.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_baselines(studies: dict, path: Path) -> None:
    """Event study with the 2019 baseline vs the 2022-23 review baseline."""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    series = [("log_rent", "2019 listings", BLUE),
              ("log_rent, 2022-23 rev.", "2022-23 reviews", AQUA)]
    for key, label, color in series:
        es, test = studies[key]
        x = es["date"]
        ax.fill_between(x, es["ci_low"] * 100, es["ci_high"] * 100, color=color,
                        alpha=0.15, linewidth=0)
        ax.plot(x, es["coef"] * 100, color=color, linewidth=2, marker="o", markersize=3.5,
                label=f"{label} (pre-trend test {fmt_p(test['p_f'])})")
        ax.annotate(label, (x.iloc[-1], es["coef"].iloc[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    law = pd.Timestamp("2023-09-05")
    ax.axvline(law, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(law, ax.get_ylim()[1], "  Local Law 18 enforced (Sept 2023)",
            color=TEXT_2, fontsize=9, va="top")
    ax.set_ylabel("Effect on rent per 1 SD of the\npre-law Airbnb measure (%)",
                  color=TEXT, fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92),
              labelcolor=TEXT)
    ax.set_title("Event study with two pre-law Airbnb baselines",
                 fontsize=13, color=TEXT, loc="left")
    ax.text(0, -0.13, "Reference month: Aug 2023. ZIP and month FE, ACS controls, 95% CI "
            "clustered by ZIP. 2022-23 reviews cover only listings\nstill on Airbnb in "
            "2026, so they undercount activity the law removed.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    require(CLEAN / "rent_panel.csv", CLEAN / "airbnb_zip_prelaw_reviews.csv")
    RESULTS.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    p = load_sample()
    reg = run_models(p)
    reg.to_csv(RESULTS / "rent_regressions.csv", index=False)

    studies = {y: event_study(p, y) for y in ("log_rent", "log_rent_sa")}
    studies["log_rent, 2022-23 rev."] = event_study(p, "log_rent", "conc_rev_sd")
    pd.concat([es for es, _ in studies.values()]).to_csv(
        RESULTS / "event_study.csv", index=False)

    report = write_report(reg, studies, p)
    (RESULTS / "rent_regressions.txt").write_text(report, encoding="utf-8")
    print("\n" + report.split("Event study coefficients")[0])

    plot_event_study(studies, FIG_DIR / "event_study_rent.png")
    plot_baselines(studies, FIG_DIR / "event_study_baselines.png")
    print(f"Written: {RESULTS}, {FIG_DIR}")


if __name__ == "__main__":
    main()
