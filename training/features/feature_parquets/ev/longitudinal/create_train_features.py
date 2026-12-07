from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[5]
OUTPUT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "sqlite" / "source_runtime_training.db"
PSRC_DATABASE_PATH = ROOT_DIR / "sqlite" / "staging" / "PSRC_ev_status.db"
PERIODS_PER_DAY = 96
TARGET_OFFSETS = tuple(range(1, PERIODS_PER_DAY))
MAX_DATES_PER_QUERY = 800

sys.path.insert(0, str(ROOT_DIR))

from training.features.ev_status_features import (  # noqa: E402
    _add_ev_station_sequence_features,
    _add_ev_status_features_channel_neutral,
)
from training.features.feature_parquets._calendar_features import (  # noqa: E402
    _add_calendar_features,
)
from training.features.feature_parquets._longitudinal import (  # noqa: E402
    entity_output_dir,
    read_training_profiles,
)


def _read_entity_profiles(
    connection: sqlite3.Connection,
    entity_id: str,
    dates: list[str],
    work_days: dict[str, int],
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    profiles: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for start in range(0, len(dates), MAX_DATES_PER_QUERY):
        date_chunk = dates[start : start + MAX_DATES_PER_QUERY]
        placeholders = ", ".join("?" for _ in date_chunk)
        status = pd.read_sql_query(
            f"""
            SELECT date, period, status
            FROM psrc.ev_status
            WHERE veh_id = ? AND date IN ({placeholders})
            ORDER BY date, period
            """,
            connection,
            params=[entity_id, *date_chunk],
        )
        station = pd.read_sql_query(
            f"""
            SELECT date, period, at_charging_station
            FROM psrc.ev_at_charging_station
            WHERE veh_id = ? AND date IN ({placeholders})
            ORDER BY date, period
            """,
            connection,
            params=[entity_id, *date_chunk],
        )
        station_by_date = {
            str(profile_date): day.reset_index(drop=True)
            for profile_date, day in station.groupby("date", sort=True)
        }

        for profile_date, status_day in status.groupby("date", sort=True):
            profile_date = str(profile_date)
            if status_day["period"].tolist() != list(range(1, PERIODS_PER_DAY + 1)):
                raise ValueError(
                    f"PSRC {entity_id} {profile_date}: expected status periods 1-"
                    f"{PERIODS_PER_DAY}"
                )
            status_values = status_day["status"].to_numpy(dtype=int)
            if not set(status_values).issubset({0, 1, 2}):
                raise ValueError(
                    f"PSRC {entity_id} {profile_date}: invalid status values"
                )
            station_day = station_by_date.get(profile_date)
            if work_days[profile_date] and station_day is None:
                raise ValueError(
                    f"PSRC work-day {entity_id} {profile_date} has no station profile"
                )
            if not work_days[profile_date] and station_day is not None:
                raise ValueError(
                    f"PSRC non-work-day {entity_id} {profile_date} has station rows"
                )
            if station_day is None:
                station_day = pd.DataFrame(
                    {
                        "period": range(1, PERIODS_PER_DAY + 1),
                        "at_charging_station": [0] * PERIODS_PER_DAY,
                    }
                )
            elif station_day["period"].tolist() != list(
                range(1, PERIODS_PER_DAY + 1)
            ):
                raise ValueError(
                    f"PSRC {entity_id} {profile_date}: expected charging-station "
                    f"periods 1-{PERIODS_PER_DAY}"
                )

            station_values = station_day["at_charging_station"].to_numpy(dtype=int)
            if not set(station_values).issubset({0, 1}):
                raise ValueError(
                    f"PSRC {entity_id} {profile_date}: invalid charging-station flags"
                )
            if any(
                flag and status_value != 2
                for flag, status_value in zip(station_values, status_values)
            ):
                raise ValueError(
                    f"PSRC {entity_id} {profile_date}: station flag set while "
                    "vehicle is not parked"
                )
            profiles[profile_date] = (
                status_day.reset_index(drop=True),
                station_day,
            )

    missing_dates = sorted(set(dates) - profiles.keys())
    if missing_dates:
        raise ValueError(
            f"PSRC {entity_id} is missing manifest status profiles: "
            f"{missing_dates[:5]}"
        )
    return profiles


def _make_profile_features(
    status_profile: pd.DataFrame,
    station_profile: pd.DataFrame,
    entity_id: str,
    profile_date: str,
    work_day: int,
) -> pd.DataFrame:
    profile_id = f"{entity_id}-{profile_date}"
    feature_df = pd.DataFrame(
        {
            "profile_id": profile_id,
            "veh_id": entity_id,
            "household_id": entity_id,
            "date": profile_date,
            "timestep": status_profile["period"].astype(int),
            "status": status_profile["status"].astype(int),
            "work_day": work_day,
            "at_charging_station": station_profile[
                "at_charging_station"
            ].astype(int),
        }
    )
    feature_df = _add_ev_status_features_channel_neutral(
        feature_df,
        group_cols=("profile_id",),
        target_fill_value=-1,
    )
    feature_df = _add_calendar_features(feature_df, profile_date)
    feature_df = _add_ev_station_sequence_features(
        feature_df,
        group_cols=("profile_id",),
    )
    grouped_status = feature_df.groupby("profile_id")["status"]
    target_features = {
        f"y{offset}": grouped_status.shift(-offset).fillna(-1).astype(int)
        for offset in TARGET_OFFSETS
    }
    grouped_station = feature_df.groupby("profile_id")["at_charging_station"]
    target_features.update(
        {
            f"station_y{offset}": grouped_station.shift(-offset).fillna(-1).astype(int)
            for offset in TARGET_OFFSETS
        }
    )
    feature_df = pd.concat(
        [feature_df, pd.DataFrame(target_features, index=feature_df.index)],
        axis=1,
    )
    leading_columns = [
        "profile_id",
        "veh_id",
        "household_id",
        "date",
        "timestep",
        "status",
    ]
    return feature_df[leading_columns + [
        column for column in feature_df.columns if column not in leading_columns
    ]]


def create_train_features() -> None:
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"Training database not found: {DATABASE_PATH}")
    if not PSRC_DATABASE_PATH.is_file():
        raise FileNotFoundError(f"PSRC staging database not found: {PSRC_DATABASE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            "ATTACH DATABASE ? AS psrc",
            (str(PSRC_DATABASE_PATH),),
        )
        profiles_by_entity = read_training_profiles(connection, "ev_status")
        work_days = {
            (str(entity_id), str(profile_date)): int(work_day)
            for entity_id, profile_date, work_day in connection.execute(
                """
                SELECT entity_id, profile_date, work_day
                FROM longitudinal_profile_manifest
                WHERE target = 'ev_status' AND split = 'train'
                """
            )
        }

        for entity_id, dates in profiles_by_entity.items():
            entity_work_days = {
                profile_date: work_days[(entity_id, profile_date)]
                for profile_date in dates
            }
            profiles = _read_entity_profiles(
                connection,
                entity_id,
                dates,
                entity_work_days,
            )
            features = [
                _make_profile_features(
                    *profiles[profile_date],
                    entity_id,
                    profile_date,
                    work_days[(entity_id, profile_date)],
                )
                for profile_date in dates
            ]
            output_dir = entity_output_dir(OUTPUT_DIR, entity_id)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "ev_status_features.parquet"
            pd.concat(features, ignore_index=True).to_parquet(output_path, index=False)
            print(
                f"PSRC {entity_id}: {len(dates)} training profiles, "
                f"{sum(len(frame) for frame in features)} rows -> {output_path}"
            )


if __name__ == "__main__":
    create_train_features()
