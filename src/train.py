from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline

from src.features import (
    DEFAULT_SWINGS_CSV,
    build_preprocessor,
    get_pitcher_cv,
    get_pitcher_grouped_split,
    load_modeling_data,
)

SEED = 42
OUT_DIR = Path("data/processed")

# name -> (estimator, hyperparameter grid)
CANDIDATES = {
    "baseline_rate": (DummyClassifier(strategy="prior"), {}),
    "logistic_l2": (
        LogisticRegression(l1_ratio=0.0, max_iter=1000, random_state=SEED),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "logistic_l1": (
        LogisticRegression(
            l1_ratio=1.0, solver="newton-cd-gram", max_iter=1000, random_state=SEED
        ),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEED),
        {"model__max_depth": [8, 12], "model__min_samples_leaf": [25, 100]},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(subsample=0.8, random_state=SEED),
        {
            "model__n_estimators": [150, 300],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 4],
        },
    ),
}


def score(y, p) -> dict[str, float]:
    return {
        "log_loss": float(log_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def main(csv_path: Path = DEFAULT_SWINGS_CSV) -> None:
    df, num_cols, cat_cols = load_modeling_data(csv_path)
    features = num_cols + cat_cols
    train_df, test_df = get_pitcher_grouped_split(df)
    X, y, groups = train_df[features], train_df["whiff"], train_df["pitcher"]
    cv = get_pitcher_cv(n_splits=5)

    rows, fitted = [], {}
    for name, (estimator, grid) in CANDIDATES.items():
        print(f"Tuning {name}...", flush=True)
        pipe = Pipeline(
            [("prep", build_preprocessor(num_cols, cat_cols)), ("model", estimator)]
        )
        search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_log_loss", n_jobs=-1)
        search.fit(X, y, groups=groups)
        fitted[name] = search.best_estimator_
        oof = cross_val_predict(
            search.best_estimator_, X, y, groups=groups, cv=cv,
            method="predict_proba", n_jobs=-1,
        )[:, 1]
        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        rows.append({"model": name, "best_params": best, **score(y, oof)})

    results = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    print(results.to_string(index=False))

    best_name = results.loc[0, "model"]
    test_probs = fitted[best_name].predict_proba(test_df[features])[:, 1]
    test = {
        "best_model": best_name,
        "n_swings": len(test_df),
        "n_pitchers": int(test_df["pitcher"].nunique()),
        **score(test_df["whiff"], test_probs),
    }
    print(test)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], OUT_DIR / "final_model.joblib")
    (OUT_DIR / "model_metrics.json").write_text(
        json.dumps({"cv_results": results.to_dict(orient="records"), "test": test}, indent=2)
    )


if __name__ == "__main__":
    main()