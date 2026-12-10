"""
Predict log Airbnb price for short-stay and monthly listings.

Compares a neighbourhood-median baseline, ridge, random forest, and XGBoost
with 5-fold cross-validation grouped by neighbourhood. The best structured
model is refit with description TF-IDF. SHAP is computed for XGBoost.

Usage:
    python 05_modeling/02_model_prices.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import CLEAN, FIGURES, MPLCONFIG  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = CLEAN / "listings_model.csv"
FIG_DIR = FIGURES

STAYS = ("short_stay", "monthly")
BOROUGH_ORDER = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
ROOM_ORDER = ["Entire home/apt", "Private room", "Hotel room", "Shared room"]
CATEGORICAL = ["room_type", "borough"]
MODELS = ("ridge", "random_forest", "xgboost")

NUMERIC = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "bedrooms_missing", "beds_missing", "bathrooms_missing",
    "shared_bath", "amenities_count",
    "host_is_superhost", "superhost_missing", "host_tenure_years",
    "host_listing_count", "no_reviews", "review_count",
    "mean_comment_length", "review_sentiment", "description_missing",
    "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin",
    "review_scores_communication", "review_scores_location",
    "review_scores_value",
]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    amenities = sorted(col for col in df.columns if col.startswith("amenity_"))
    return [col for col in NUMERIC + amenities if col in df.columns]


def folds_for(df: pd.DataFrame):
    groups = df["neighbourhood"].to_numpy()
    return list(GroupKFold(n_splits=5).split(df, groups=groups))


def design_matrices(train: pd.DataFrame, test: pd.DataFrame, text: bool):
    """Numeric and one-hot features. Review text fields are filled from the training fold."""
    train = train.copy()
    test = test.copy()
    length_fill = train["mean_comment_length"].median()
    if pd.isna(length_fill):
        length_fill = 0.0
    for frame in (train, test):
        frame["review_sentiment"] = frame["review_sentiment"].fillna(0.0)
        frame["mean_comment_length"] = frame["mean_comment_length"].fillna(length_fill)

    columns = numeric_columns(train)
    for frame in (train, test):
        frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_cat = encoder.fit_transform(train[CATEGORICAL].astype("string").fillna("missing"))
    test_cat = encoder.transform(test[CATEGORICAL].astype("string").fillna("missing"))
    names = columns + encoder.get_feature_names_out(CATEGORICAL).tolist()
    x_train = np.hstack([train[columns].to_numpy(dtype=float), train_cat])
    x_test = np.hstack([test[columns].to_numpy(dtype=float), test_cat])

    if text:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=5)
        train_text = vectorizer.fit_transform(train["description"].fillna("").astype(str))
        test_text = vectorizer.transform(test["description"].fillna("").astype(str))
        x_train = np.hstack([x_train, train_text.toarray()])
        x_test = np.hstack([x_test, test_text.toarray()])
        names += [f"tfidf_{term}" for term in vectorizer.get_feature_names_out()]
    return x_train, x_test, names


def make_model(name: str):
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=0,
        )
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=0,
        )
    raise KeyError(name)


def fit_predict(name: str, x_train, y_train, x_test):
    model = make_model(name)
    if name == "ridge":
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
    model.fit(x_train, y_train)
    return model.predict(x_test)


def score(y_log, pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_log, pred))),
        "mae": float(mean_absolute_error(y_log, pred)),
        "r2": float(r2_score(y_log, pred)),
        "mae_dollars": float(mean_absolute_error(np.exp(y_log), np.exp(pred))),
    }


def baseline_oof(df: pd.DataFrame, fold_list, by: str | None) -> np.ndarray:
    """Median predictor. Grouped CV holds out whole neighbourhoods, so a
    neighbourhood median is unavailable for every test row and is not used."""
    oof = np.empty(len(df))
    for train_idx, test_idx in fold_list:
        train = df.iloc[train_idx]
        fallback = float(train["log_price"].median())
        if by is None:
            oof[test_idx] = fallback
            continue
        medians = train.groupby(by)["log_price"].median()
        oof[test_idx] = df.iloc[test_idx][by].map(medians).fillna(fallback).to_numpy()
    return oof


def model_oof(df: pd.DataFrame, fold_list, name: str, text: bool) -> np.ndarray:
    oof = np.empty(len(df))
    y = df["log_price"].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(fold_list, start=1):
        x_train, x_test, _ = design_matrices(df.iloc[train_idx], df.iloc[test_idx], text)
        oof[test_idx] = fit_predict(name, x_train, y[train_idx], x_test)
        print(f"    fold {fold}/5")
    return oof


def plot_distributions(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for row, stay in enumerate(STAYS):
        sub = df[df["stay_type"] == stay]
        for col, (feature, order) in enumerate(
            (("borough", BOROUGH_ORDER), ("room_type", ROOM_ORDER))
        ):
            ax = axes[row, col]
            data = [sub.loc[sub[feature] == level, "price"].to_numpy() for level in order]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(order) + 1), order)
            ax.set_title(f"{stay.replace('_', ' ')} by {feature.replace('_', ' ')}")
            ax.tick_params(axis="x", labelrotation=20)
            if col == 0:
                ax.set_ylabel("Price per night ($)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictions(panels: list[dict], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, panel in zip(axes, panels):
        ax.scatter(panel["actual"], panel["predicted"], s=8, alpha=0.25)
        hi = max(panel["actual"].max(), panel["predicted"].max())
        ax.plot([0, hi], [0, hi], color="black", linewidth=1)
        ax.set_xlabel("Actual price ($)")
        ax.set_ylabel("Predicted price ($)")
        ax.set_title(panel["title"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_nlp(metrics: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.35
    positions = np.arange(len(STAYS))
    series = []
    for offset, features, label in (
        (-width / 2, "structured", "Structured"),
        (width / 2, "text", "Structured + description TF-IDF"),
    ):
        heights = []
        for stay in STAYS:
            rows = metrics[(metrics["stay_type"] == stay) & (metrics["features"] == features)]
            if features == "structured":
                rows = rows[rows["model"] != "baseline"]
                rows = rows.loc[[rows["rmse"].idxmin()]]
            heights.append(float(rows["rmse"].iloc[0]))
        series.append(heights)
        bars = ax.bar(positions + offset, heights, width, label=label)
        for bar, height in zip(bars, heights):
            ax.annotate(
                f"{height:.3f}",
                (bar.get_x() + bar.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    flat = [value for heights in series for value in heights]
    pad = (max(flat) - min(flat)) * 0.8 or 0.01
    ax.set_ylim(min(flat) - pad, max(flat) + pad)
    ax.set_xticks(positions, [stay.replace("_", " ") for stay in STAYS])
    ax.set_ylabel("Cross-validated RMSE (log price)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap(df: pd.DataFrame, path: Path, title: str):
    fold_list = folds_for(df)
    train_idx, test_idx = fold_list[0]
    x_train, x_test, names = design_matrices(df.iloc[train_idx], df.iloc[test_idx], text=False)
    model = make_model("xgboost")
    model.fit(x_train, df.iloc[train_idx]["log_price"].to_numpy())
    sample_n = min(400, len(test_idx))
    take = np.random.default_rng(0).choice(len(test_idx), size=sample_n, replace=False)
    sample = pd.DataFrame(x_test[take], columns=names)
    explanation = shap.TreeExplainer(model)(sample)
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, dtype={"id": "string"}, low_memory=False)
    plot_distributions(df, FIG_DIR / "price_by_borough_room.png")

    rows = []
    prediction_panels = []
    for stay in STAYS:
        sub = df[df["stay_type"] == stay].reset_index(drop=True)
        print(f"\n[{stay}] {len(sub):,} listings, {sub['neighbourhood'].nunique()} neighbourhoods")
        fold_list = folds_for(sub)
        y = sub["log_price"].to_numpy()
        fold_id = np.empty(len(sub), dtype=int)
        for number, (_, test_idx) in enumerate(fold_list):
            fold_id[test_idx] = number

        oof = {
            "global_median": baseline_oof(sub, fold_list, by=None),
            "borough_median": baseline_oof(sub, fold_list, by="borough"),
        }
        for name in MODELS:
            print(f"  {name}")
            oof[name] = model_oof(sub, fold_list, name, text=False)

        scored = []
        for name, pred in oof.items():
            metrics = score(y, pred)
            metrics.update(stay_type=stay, model=name, features="structured")
            rows.append(metrics)
            scored.append((metrics["rmse"], name))
            print(f"  {name}: RMSE {metrics['rmse']:.3f}, "
                  f"MAE ${metrics['mae_dollars']:.0f}, R2 {metrics['r2']:.3f}")
        learned = [item for item in scored if item[1] in ("ridge", "random_forest", "xgboost")]
        best = min(learned)[1]

        print(f"  {best} + TF-IDF")
        text_pred = model_oof(sub, fold_list, best, text=True)
        text_metrics = score(y, text_pred)
        text_metrics.update(stay_type=stay, model=best, features="text")
        rows.append(text_metrics)
        print(f"  {best} + text: RMSE {text_metrics['rmse']:.3f}, "
              f"MAE ${text_metrics['mae_dollars']:.0f}, R2 {text_metrics['r2']:.3f}")

        held = fold_id == 0
        prediction_panels.append({
            "actual": np.exp(y[held]),
            "predicted": np.exp(oof[best][held]),
            "title": f"{stay.replace('_', ' ')}: {best.replace('_', ' ')}, fold 1",
        })

        shap_name = "shap_summary.png" if stay == "short_stay" else "shap_summary_monthly.png"
        print(f"  SHAP -> {shap_name}")
        plot_shap(sub, FIG_DIR / shap_name, f"Short-stay log price" if stay == "short_stay" else "Monthly log price")

    metrics_df = pd.DataFrame(rows)[
        ["stay_type", "model", "features", "rmse", "mae", "r2", "mae_dollars"]
    ]
    metrics_df.to_csv(FIG_DIR / "price_metrics.csv", index=False)
    plot_predictions(prediction_panels, FIG_DIR / "pred_vs_actual.png")
    plot_nlp(metrics_df, FIG_DIR / "nlp_comparison.png")
    print(f"\nWrote metrics and figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
