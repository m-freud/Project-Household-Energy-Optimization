from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[5]
OUTPUT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "sqlite" / "source_runtime_training.db"
CH_DATABASE_PATH = ROOT_DIR / "sqlite" / "staging" / "CH_loads.db"
PERIODS_PER_DAY = 96
TARGET_OFFSETS = tuple(range(1, PERIODS_PER_DAY))
MAX_DATES_PER_QUERY = 800

sys.path.insert(0, str(ROOT_DIR))

from training.features.base_load_features import _add_base_load_features  # noqa: E402
from training.features.feature_parquets._calendar_features import (  # noqa: E402
    _add_calendar_features,
)
from training.features.feature_parquets._longitudinal import (  # noqa: E402
    entity_output_dir,
    read_training_profiles,
)


def _read_entity_days(
    connection: sqlite3.Connection,
    entity_id: str,
    dates: list[str],
) -> dict[str, pd.DataFrame]:
    if not entity_id.isdigit():
        raise ValueError(f"Invalid CH source household ID: {entity_id!r}")

    profiles: dict[str, pd.DataFrame] = {}
    for start in range(0, len(dates), MAX_DATES_PER_QUERY):
        date_chunk = dates[start : start + MAX_DATES_PER_QUERY]
        placeholders = ", ".join("?" for _ in date_chunk)
        days = pd.read_sql_query(
            f"""
            SELECT substr(timestamp_utc, 1, 10) AS date, period, "{entity_id}" AS base_load
            FROM ch.load
            WHERE substr(timestamp_utc, 1, 10) IN ({placeholders})
            ORDER BY date, period
            """,
            connection,
            params=date_chunk,
        )
        for profile_date, day in days.groupby("date", sort=True):
            if day["period"].tolist() != list(range(1, PERIODS_PER_DAY + 1)):
                raise ValueError(
                    f"CH {entity_id} {profile_date}: expected periods 1-"
                    f"{PERIODS_PER_DAY}"
                )
            values = day["base_load"].to_numpy(dtype=float)
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"CH {entity_id} {profile_date}: invalid load values")
            profiles[str(profile_date)] = day.reset_index(drop=True)

    missing_dates = sorted(set(dates) - profiles.keys())
    if missing_dates:
        raise ValueError(
            f"CH {entity_id} is missing manifest profiles: {missing_dates[:5]}"
        )
    return profiles


def _make_profile_features(
    day: pd.DataFrame,
    entity_id: str,
    profile_date: str,
) -> pd.DataFrame:
    feature_df = pd.DataFrame(
        {
            "profile_id": f"{entity_id}-{profile_date}",
            "household_id": int(entity_id),
            "date": profile_date,
            "timestep": day["period"].astype(int),
            "base_load": day["base_load"].astype(float),
        }
    )
    group_cols = ("household_id", "date")
    feature_df = _add_base_load_features(
        feature_df,
        group_cols=group_cols,
        target_fill_value=-1.0,
    )
    feature_df = _add_calendar_features(feature_df, profile_date)
    grouped_values = feature_df.groupby(list(group_cols))["base_load"]
    target_features = {
        f"y{offset}": grouped_values.shift(-offset).fillna(-1.0).astype(float)
        for offset in TARGET_OFFSETS
    }
    feature_df = pd.concat(
        [feature_df, pd.DataFrame(target_features, index=feature_df.index)],
        axis=1,
    )
    leading_columns = ["profile_id", "household_id", "date", "timestep", "base_load"]
    feature_df = feature_df[leading_columns + [
        column for column in feature_df.columns if column not in leading_columns
    ]]
    float_columns = feature_df.select_dtypes(include="floating").columns
    feature_df[float_columns] = feature_df[float_columns].round(3)
    return feature_df


def create_train_features() -> None:
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"Training database not found: {DATABASE_PATH}")
    if not CH_DATABASE_PATH.is_file():
        raise FileNotFoundError(f"CH staging database not found: {CH_DATABASE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("ATTACH DATABASE ? AS ch", (str(CH_DATABASE_PATH),))
        profiles_by_entity = read_training_profiles(connection, "load")
        for entity_id, dates in profiles_by_entity.items():
            days = _read_entity_days(connection, entity_id, dates)
            features = [
                _make_profile_features(days[profile_date], entity_id, profile_date)
                for profile_date in dates
            ]
            output_dir = entity_output_dir(OUTPUT_DIR, entity_id)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "ch_load_features.parquet"
            pd.concat(features, ignore_index=True).to_parquet(output_path, index=False)
            print(
                f"CH {entity_id}: {len(dates)} training profiles, "
                f"{sum(len(frame) for frame in features)} rows -> {output_path}"
            )


if __name__ == "__main__":
    create_train_features()
