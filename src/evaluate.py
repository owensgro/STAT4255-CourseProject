from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.features import (
    DEFAULT_SWINGS_CSV,
    build_preprocessor,
    get_pitcher_grouped_split,
    load_modeling_data,
)


def run_diagnostics(
    csv_path: Path = DEFAULT_SWINGS_CSV,
    fig_dir: Path = Path("reports/figures"),
    out_dir: Path = Path("data/processed"),
) -> None:
    """Compute held-out permutation importance, calibration curve, and SF Giants breakdown."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, num_cols, cat_cols = load_modeling_data(csv_path)
    feature_cols = num_cols + cat_cols
    train_df, test_df = get_pitcher_grouped_split(df)

    pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(num_cols, cat_cols)),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.8,
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(train_df[feature_cols], train_df["whiff"])

    X_test = test_df[feature_cols]
    y_test = test_df["whiff"].to_numpy()
    test_probs = pipe.predict_proba(X_test)[:, 1]

    perm = permutation_importance(
        pipe,
        X_test,
        y_test,
        scoring="neg_log_loss",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    print("=== Top 12 Features by Held-Out Permutation Importance (Log-Loss) ===")
    print(imp_df.head(12).to_string(index=False))

    top_imp = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.barh(
        top_imp["feature"],
        top_imp["importance_mean"],
        xerr=top_imp["importance_std"],
        color="#2b5c8f",
        alpha=0.9,
    )
    ax.set_xlabel("Mean Log-Loss Increase When Permuted (Higher = More Important)")
    ax.set_title("Held-Out Permutation Feature Importance (Gradient Boosting)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "permutation_importance.png")
    plt.close(fig)

    prob_true, prob_pred = calibration_curve(y_test, test_probs, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax.plot(prob_pred, prob_true, marker="o", color="#fd5a1e", linewidth=2, label="Gradient Boosting")
    ax.set_xlabel("Mean Predicted Whiff Probability")
    ax.set_ylabel("Observed Whiff Frequency")
    ax.set_title("Held-Out Calibration Curve (Quantile Bins)")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_curve.png")
    plt.close(fig)

    df_all = df.copy()
    df_all["pred_whiff"] = pipe.predict_proba(df_all[feature_cols])[:, 1]
    df_all["split"] = np.where(df_all["pitcher"].isin(test_df["pitcher"]), "Test", "Train")

    sf_all = df_all[df_all["is_sf_giants"] == 1].copy()
    sf_summary = (
        sf_all.groupby(["player_name", "split"], as_index=False)
        .agg(
            swings=("whiff", "count"),
            actual_whiff_rate=("whiff", "mean"),
            pred_whiff_rate=("pred_whiff", "mean"),
            avg_delta_speed=("delta_release_speed", "mean"),
            avg_break_diff_in=("total_break_diff_in", "mean"),
        )
        .sort_values(["split", "swings"], ascending=[True, False])
    )
    sf_summary["whiff_over_expected"] = (
        sf_summary["actual_whiff_rate"] - sf_summary["pred_whiff_rate"]
    )
    sf_summary.to_csv(out_dir / "sf_giants_pitcher_summary.csv", index=False)

    print("\n=== San Francisco Giants Pitcher Breakdown (Full 2025 Regular Season) ===")
    print(sf_summary.to_string(index=False))


if __name__ == "__main__":
    run_diagnostics()