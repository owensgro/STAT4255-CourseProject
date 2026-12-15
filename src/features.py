from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_SWINGS_CSV = Path("data/processed/breaking_swings_2025-04-01_2025-05-31.csv")

NUMERIC_FEATURES = [
    "release_speed",
    "pfx_x_in",
    "pfx_z_in",
    "plate_x",
    "plate_z",
    "release_spin_rate",
    "delta_release_speed",
    "delta_pfx_x_in",
    "delta_pfx_z_in",
    "delta_plate_x",
    "delta_plate_z",
    "delta_release_pos_x",
    "delta_release_pos_z",
    "total_break_diff_in",
    "plate_tunnel_diff",
    "balls",
    "strikes",
    "two_strikes",
    "same_hand",
]

CATEGORICAL_FEATURES = [
    "pitch_type",
    "stand",
    "p_throws",
]


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add movement/tunneling differentials, count state, and platoon features."""
    out = df.copy()

    if {"delta_pfx_x_in", "delta_pfx_z_in"}.issubset(out.columns):
        out["total_break_diff_in"] = np.hypot(
            out["delta_pfx_x_in"], out["delta_pfx_z_in"]
        )

    if {"delta_plate_x", "delta_plate_z"}.issubset(out.columns):
        out["plate_tunnel_diff"] = np.hypot(out["delta_plate_x"], out["delta_plate_z"])

    if "strikes" in out.columns:
        out["two_strikes"] = (out["strikes"] == 2).astype(int)

    if {"stand", "p_throws"}.issubset(out.columns):
        out["same_hand"] = (out["stand"] == out["p_throws"]).astype(int)

    return out


def load_modeling_data(
    csv_path: Path = DEFAULT_SWINGS_CSV,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load processed swings CSV, add engineered features, and return feature lists."""
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna(subset=["whiff", "pitcher"]).copy()
    df["whiff"] = df["whiff"].astype(int)

    df = engineer_domain_features(df)

    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    for col in cat_cols:
        df[col] = df[col].fillna("MISSING").astype(str)

    return df, num_cols, cat_cols


def get_pitcher_grouped_split(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train/test by pitcher ID so no pitcher leaks across sets."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(df, df["whiff"], groups=df["pitcher"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """Create leakage-safe preprocessing pipeline (fit inside CV folds only)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )


def get_pitcher_cv(n_splits: int = 5) -> GroupKFold:
    """Return a cross-validator grouped by pitcher."""
    return GroupKFold(n_splits=n_splits)


if __name__ == "__main__":
    df, num_cols, cat_cols = load_modeling_data()
    train_df, test_df = get_pitcher_grouped_split(df)
    overlap = set(train_df["pitcher"]).intersection(set(test_df["pitcher"]))

    print(f"Rows: {len(df):,} | Numeric features: {len(num_cols)} | Categorical: {len(cat_cols)}")
    print(f"Train rows: {len(train_df):,} ({train_df['pitcher'].nunique()} pitchers)")
    print(f"Test rows:  {len(test_df):,} ({test_df['pitcher'].nunique()} pitchers)")
    print(f"Pitcher overlap between train and test: {len(overlap)}")