from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from src.features import (
    DEFAULT_SWINGS_CSV,
    build_preprocessor,
    get_pitcher_cv,
    get_pitcher_grouped_split,
    load_modeling_data,
)


def evaluate_models_grouped_cv(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Evaluate candidate classifiers under pitcher-grouped cross-validation."""
    X = train_df[feature_cols]
    y = train_df["whiff"].to_numpy()
    groups = train_df["pitcher"].to_numpy()
    cv = get_pitcher_cv(n_splits=n_splits)

    candidates: dict[str, object] = {
        "logistic_l2": LogisticRegression(
            alpha=2.0, l1_ratio=0.0, max_iter=1000, random_state=42
        ),
        "logistic_l1": LogisticRegression(
            alpha=2.0,
            l1_ratio=1.0,
            solver="newton-cd-gram",
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=25,
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        ),
    }

    summary_rows = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        oof_probs = np.zeros(len(train_df), dtype=float)
        fold_log_losses = []
        fold_aucs = []

        for train_idx, val_idx in cv.split(X, y, groups=groups):
            pipe = Pipeline(
                steps=[
                    ("prep", build_preprocessor(num_cols, cat_cols)),
                    ("model", estimator),
                ]
            )
            pipe.fit(X.iloc[train_idx], y[train_idx])
            val_probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
            oof_probs[val_idx] = val_probs

            fold_log_losses.append(log_loss(y[val_idx], val_probs))
            fold_aucs.append(roc_auc_score(y[val_idx], val_probs))

        summary_rows.append(
            {
                "model": name,
                "oof_log_loss": log_loss(y, oof_probs),
                "mean_fold_log_loss": float(np.mean(fold_log_losses)),
                "oof_roc_auc": roc_auc_score(y, oof_probs),
                "mean_fold_roc_auc": float(np.mean(fold_aucs)),
                "oof_brier": brier_score_loss(y, oof_probs),
            }
        )

        full_pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(num_cols, cat_cols)),
                ("model", estimator),
            ]
        )
        full_pipe.fit(X, y)
        fitted_pipelines[name] = full_pipe

    results_df = pd.DataFrame(summary_rows).sort_values("oof_log_loss").reset_index(drop=True)
    return results_df, fitted_pipelines


def main(
    csv_path: Path = DEFAULT_SWINGS_CSV,
    metrics_out: Path = Path("data/processed/model_metrics.json"),
) -> None:
    df, num_cols, cat_cols = load_modeling_data(csv_path)
    feature_cols = num_cols + cat_cols
    train_df, test_df = get_pitcher_grouped_split(df)

    results_df, pipelines = evaluate_models_grouped_cv(
        train_df=train_df,
        feature_cols=feature_cols,
        num_cols=num_cols,
        cat_cols=cat_cols,
        n_splits=5,
    )

    print("=== 5-Fold Pitcher-Grouped CV (Train Set) ===")
    print(results_df.to_string(index=False))

    best_name = results_df.loc[0, "model"]
    best_pipe = pipelines[best_name]

    X_test = test_df[feature_cols]
    y_test = test_df["whiff"].to_numpy()
    test_probs = best_pipe.predict_proba(X_test)[:, 1]

    test_metrics = {
        "best_model": best_name,
        "test_log_loss": float(log_loss(y_test, test_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
        "test_brier": float(brier_score_loss(y_test, test_probs)),
    }

    print(f"\n=== Held-Out Pitcher Test Set ({best_name}) ===")
    print(
        f"Log-Loss: {test_metrics['test_log_loss']:.4f} | "
        f"ROC-AUC: {test_metrics['test_roc_auc']:.4f} | "
        f"Brier: {test_metrics['test_brier']:.4f}"
    )

    if "is_sf_giants" in test_df.columns:
        sf_mask = test_df["is_sf_giants"] == 1
        if sf_mask.any():
            sf_actual = float(y_test[sf_mask].mean())
            sf_pred = float(test_probs[sf_mask].mean())
            test_metrics["sf_test_swings"] = int(sf_mask.sum())
            test_metrics["sf_actual_whiff_rate"] = sf_actual
            test_metrics["sf_pred_whiff_rate"] = sf_pred
            print(
                f"SF Giants (test): {int(sf_mask.sum())} swings | "
                f"Actual: {sf_actual:.4f} | Predicted: {sf_pred:.4f}"
            )

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(
        json.dumps(
            {"cv_results": results_df.to_dict(orient="records"), "test": test_metrics},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()