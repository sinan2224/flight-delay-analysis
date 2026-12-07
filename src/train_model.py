"""Train and evaluate pre-departure flight delay prediction models."""

from pathlib import Path
import duckdb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = str(PROJECT_ROOT / "data" / "processed" / "flights_clean.parquet").replace("\\", "/")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Pre-departure features ONLY:
# IMPORTANT - Data Leakage Prevention:
# We intentionally EXCLUDE dep_delay, actual departure/arrival times, and delay-cause
# columns (carrier_delay, weather_delay, etc.) because none of those are known
# before a flight takes off. Including them would leak future outcome information
# into the model and make offline accuracy artificially high but useless in practice.
FEATURES = [
    "airline",
    "origin",
    "destination",
    "sched_dep_hour",
    "day_of_week",
    "month",
    "distance",
]
TARGET = "delayed"
SPLIT_DATE = "2026-07-01"  # First 9 months train, last 3 months test


def load_train_test_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load cleaned Parquet data and split chronologically by flight_date."""
    con = duckdb.connect()
    query = f"""
        SELECT
            flight_date,
            airline,
            origin,
            destination,
            sched_dep_hour,
            day_of_week,
            month,
            distance,
            CAST(arr_delay >= 15 AS INTEGER) AS delayed
        FROM read_parquet('{PARQUET_PATH}')
    """
    df = con.execute(query).df()

    train_mask = df["flight_date"] < pd.Timestamp(SPLIT_DATE)
    train_df = df.loc[train_mask]
    test_df = df.loc[~train_mask]

    return (
        train_df[FEATURES],
        train_df[TARGET],
        test_df[FEATURES],
        test_df[TARGET],
    )


def build_logistic_baseline() -> Pipeline:
    """Build a Logistic Regression baseline with one-hot encoded categories."""
    cat_cols = ["airline", "origin", "destination", "sched_dep_hour", "day_of_week", "month"]
    prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), ["distance"]),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", prep),
            (
                "clf",
                LogisticRegression(
                    max_iter=300,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def build_gradient_boosting() -> Pipeline:
    """Build a HistGradientBoosting model using target encoding for airport/airline codes."""
    high_card_cols = ["airline", "origin", "destination"]
    num_cols = ["sched_dep_hour", "day_of_week", "month", "distance"]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    prep = ColumnTransformer(
        transformers=[
            ("te", TargetEncoder(smooth="auto", cv=cv), high_card_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", prep),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.08,
                    max_leaf_nodes=63,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute ROC-AUC, precision, recall, and confusion matrix on the test set."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    print(f"\n=== {name} ===")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=predicted [0,1]):")
    print(cm)

    return {
        "model": name,
        "roc_auc": round(float(auc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "cm": cm,
    }


def save_plots(best_name: str, cm: np.ndarray, fi_df: pd.DataFrame) -> None:
    """Save confusion matrix and feature importance plots to reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["On-Time (0)", "Delayed (1)"])
    disp.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)
    ax.grid(False)
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "08_model_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Permutation Feature Importance
    fi_sorted = fi_df.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bars = ax.barh(fi_sorted["feature"], fi_sorted["importance_mean"], color="#2B5C8F")
    for bar, val in zip(bars, fi_sorted["importance_mean"]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, fi_sorted["importance_mean"].max() * 1.2)
    ax.set_title(f"Permutation Feature Importance (ROC-AUC Drop) - {best_name}")
    ax.set_xlabel("Mean Decrease in ROC-AUC When Shuffled")
    ax.set_ylabel("Pre-Departure Feature")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "09_model_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading chronological train/test split...", flush=True)
    X_train, y_train, X_test, y_test = load_train_test_split()
    print(f"Train rows (before {SPLIT_DATE}): {len(X_train):,} (delay rate: {y_train.mean()*100:.2f}%)", flush=True)
    print(f"Test rows  (from   {SPLIT_DATE}): {len(X_test):,} (delay rate: {y_test.mean()*100:.2f}%)", flush=True)

    # 1. Baseline: Logistic Regression
    print("\nTraining Logistic Regression baseline...", flush=True)
    lr_model = build_logistic_baseline()
    lr_model.fit(X_train, y_train)
    lr_metrics = evaluate_model("Logistic Regression (Baseline)", lr_model, X_test, y_test)

    # 2. Gradient Boosting
    print("\nTraining HistGradientBoosting model...", flush=True)
    gb_model = build_gradient_boosting()
    gb_model.fit(X_train, y_train)
    gb_metrics = evaluate_model("HistGradientBoosting", gb_model, X_test, y_test)

    # Select best model by ROC-AUC
    if gb_metrics["roc_auc"] >= lr_metrics["roc_auc"]:
        best_name = "HistGradientBoosting"
        best_model = gb_model
        best_metrics = gb_metrics
    else:
        best_name = "Logistic Regression"
        best_model = lr_model
        best_metrics = lr_metrics

    # Compute permutation importance on a 100k test sample for speed and stability
    print(f"\nComputing permutation feature importance for {best_name}...", flush=True)
    sample_idx = np.random.default_rng(42).choice(len(X_test), size=min(100_000, len(X_test)), replace=False)
    perm = permutation_importance(
        best_model,
        X_test.iloc[sample_idx],
        y_test.iloc[sample_idx],
        n_repeats=5,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    fi_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False)
    print("\nFeature Importance (Permutation ROC-AUC drop):")
    print(fi_df.to_string(index=False))

    # Save metrics, feature importance, charts, and trained model
    metrics_df = pd.DataFrame(
        [{k: v for k, v in m.items() if k != "cm"} for m in (lr_metrics, gb_metrics)]
    )
    metrics_df.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)
    fi_df.to_csv(PROCESSED_DIR / "feature_importance.csv", index=False)

    save_plots(best_name, best_metrics["cm"], fi_df)

    model_path = MODELS_DIR / "delay_model.joblib"
    joblib.dump(best_model, model_path)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved best model ({best_name}) -> {model_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
