from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from pybaseball import statcast

WHIFF_DESCRIPTIONS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul_tip",
}

SWING_DESCRIPTIONS = WHIFF_DESCRIPTIONS | {
    "hit_into_play",
    "foul",
    "foul_bunt",
    "missed_bunt",
    "bunt_foul_tip",
}

BREAKING_PITCH_TYPES = {"SL", "CU", "KC", "ST", "SV"}
FASTBALL_PITCH_TYPES = {"FF", "SI", "FC"}


def iter_date_chunks(
    start_dt: str, end_dt: str, chunk_days: int = 30
) -> list[tuple[str, str]]:
    """Split [start_dt, end_dt] into inclusive date pairs of at most chunk_days."""
    start = date.fromisoformat(start_dt)
    end = date.fromisoformat(end_dt)
    if end < start:
        raise ValueError(f"end_dt ({end_dt}) must be on or after start_dt ({start_dt}).")

    chunks: list[tuple[str, str]] = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=chunk_days - 1), end)
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)
    return chunks


def fetch_statcast_swings(
    start_dt: str,
    end_dt: str,
    raw_cache_path: Path | None = None,
) -> pd.DataFrame:
    """Fetch and cache Statcast pitch-level data as CSV for a date window."""
    if raw_cache_path is not None and raw_cache_path.exists():
        return pd.read_csv(raw_cache_path, low_memory=False)

    df = statcast(start_dt=start_dt, end_dt=end_dt)
    if df is None or df.empty:
        raise ValueError(f"No Statcast data returned for {start_dt} to {end_dt}.")

    if raw_cache_path is not None:
        raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_cache_path, index=False)

    return df


def add_pitcher_fastball_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pitcher-level fastball averages for speed, movement, and location."""
    fb = df[df["pitch_type"].isin(FASTBALL_PITCH_TYPES)].copy()
    fb["pfx_x_in"] = fb["pfx_x"] * 12.0
    fb["pfx_z_in"] = fb["pfx_z"] * 12.0

    fb_agg = (
        fb.groupby("pitcher", as_index=False)
        .agg(
            fb_n=("pitch_type", "count"),
            fb_release_speed=("release_speed", "mean"),
            fb_pfx_x_in=("pfx_x_in", "mean"),
            fb_pfx_z_in=("pfx_z_in", "mean"),
            fb_plate_x=("plate_x", "mean"),
            fb_plate_z=("plate_z", "mean"),
            fb_release_pos_x=("release_pos_x", "mean"),
            fb_release_pos_z=("release_pos_z", "mean"),
        )
    )
    return df.merge(fb_agg, on="pitcher", how="left")


def _finalize_breaking_swings(
    df: pd.DataFrame, min_fb_pitches: int = 25
) -> pd.DataFrame:
    """Filter to breaking-ball swings, define whiff target, and compute FB deltas."""
    df = add_pitcher_fastball_baselines(df)

    bb = df[
        df["pitch_type"].isin(BREAKING_PITCH_TYPES)
        & df["description"].isin(SWING_DESCRIPTIONS)
        & (df["fb_n"].fillna(0) >= min_fb_pitches)
    ].copy()

    bb["pfx_x_in"] = bb["pfx_x"] * 12.0
    bb["pfx_z_in"] = bb["pfx_z"] * 12.0
    bb["whiff"] = bb["description"].isin(WHIFF_DESCRIPTIONS).astype(int)

    bb["delta_release_speed"] = bb["release_speed"] - bb["fb_release_speed"]
    bb["delta_pfx_x_in"] = bb["pfx_x_in"] - bb["fb_pfx_x_in"]
    bb["delta_pfx_z_in"] = bb["pfx_z_in"] - bb["fb_pfx_z_in"]
    bb["delta_plate_x"] = bb["plate_x"] - bb["fb_plate_x"]
    bb["delta_plate_z"] = bb["plate_z"] - bb["fb_plate_z"]
    bb["delta_release_pos_x"] = bb["release_pos_x"] - bb["fb_release_pos_x"]
    bb["delta_release_pos_z"] = bb["release_pos_z"] - bb["fb_release_pos_z"]

    # Pitching team attribution: Top -> home team pitches; Bot -> away team pitches
    if {"home_team", "away_team", "inning_topbot"}.issubset(bb.columns):
        bb["pitcher_team"] = np.where(
            bb["inning_topbot"] == "Top", bb["home_team"], bb["away_team"]
        )
        bb["is_sf_giants"] = (bb["pitcher_team"] == "SF").astype(int)

    return bb


def build_breaking_ball_swing_dataset(
    start_dt: str = "2025-04-01",
    end_dt: str = "2025-04-14",
    min_fb_pitches: int = 25,
    data_dir: Path = Path("data"),
) -> pd.DataFrame:
    """Build swing-level breaking-ball CSV for a single date window."""
    raw_path = data_dir / "raw" / f"statcast_{start_dt}_{end_dt}.csv"
    processed_path = data_dir / "processed" / f"breaking_swings_{start_dt}_{end_dt}.csv"

    df = fetch_statcast_swings(start_dt=start_dt, end_dt=end_dt, raw_cache_path=raw_path)
    bb = _finalize_breaking_swings(df, min_fb_pitches=min_fb_pitches)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    bb.to_csv(processed_path, index=False)
    return bb


def build_multi_window_swings(
    start_dt: str = "2025-04-01",
    end_dt: str = "2025-05-31",
    chunk_days: int = 30,
    min_fb_pitches: int = 50,
    data_dir: Path = Path("data"),
) -> pd.DataFrame:
    """Fetch Statcast data in chunks, compute fastball baselines, and save CSV."""
    raw_frames: list[pd.DataFrame] = []
    for c_start, c_end in iter_date_chunks(start_dt, end_dt, chunk_days=chunk_days):
        raw_chunk_path = data_dir / "raw" / f"statcast_{c_start}_{c_end}.csv"
        chunk_df = fetch_statcast_swings(
            start_dt=c_start, end_dt=c_end, raw_cache_path=raw_chunk_path
        )
        raw_frames.append(chunk_df)

    df = pd.concat(raw_frames, ignore_index=True)
    if {"game_pk", "at_bat_number", "pitch_number"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"])

    bb = _finalize_breaking_swings(df, min_fb_pitches=min_fb_pitches)

    out_path = data_dir / "processed" / f"breaking_swings_{start_dt}_{end_dt}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bb.to_csv(out_path, index=False)
    return bb


if __name__ == "__main__":
    swing_df = build_multi_window_swings(
        start_dt="2025-04-01",
        end_dt="2025-05-31",
        chunk_days=30,
        min_fb_pitches=50,
    )
    print(f"Total breaking-ball swings: {len(swing_df):,}")
    print(f"Overall whiff rate per swing: {swing_df['whiff'].mean():.4f}")
    if "is_sf_giants" in swing_df.columns:
        sf_df = swing_df[swing_df["is_sf_giants"] == 1]
        print(
            f"SF Giants breaking-ball swings: {len(sf_df):,} | "
            f"whiff rate: {sf_df['whiff'].mean():.4f}"
        )