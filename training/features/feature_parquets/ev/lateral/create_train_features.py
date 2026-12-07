import random
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[5]
OUTPUT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "sqlite" / "source_runtime_training.db"
RANDOM_SEED = 42
PERIODS_PER_DAY = 96
PROFILES_PER_CHUNK = 100
MAX_VEHICLE_DAYS = 1_000
TARGET_OFFSETS = tuple(range(1, PERIODS_PER_DAY))
CHUNK_NAME_PATTERN = re.compile(r"ev_status_features_\d+-\d+\.parquet")

sys.path.insert(0, str(ROOT_DIR))

from training.features.ev_status_features import (  # noqa: E402
    _add_ev_status_features_channel_neutral,
    _add_ev_station_sequence_features,
)
from training.features.feature_parquets._calendar_features import (  # noqa: E402
    _add_calendar_features,
)


def _get_profile_ids(connection: sqlite3.Connection) -> list[str]:
    profile_ids = [
        row[1]
        for row in connection.execute('PRAGMA table_info("ev1_status")').fetchall()
        if row[1] != "period"
    ]
    ev2_profile_ids = {
        row[1]
        for row in connection.execute('PRAGMA table_info("ev2_status")').fetchall()
        if row[1] != "period"
    }
    if set(profile_ids) != ev2_profile_ids:
        raise ValueError("EV1 and EV2 status tables contain different vehicle-day profiles")
    station_profile_ids = {
        row[1]
        for row in connection.execute(
            'PRAGMA table_info("ev_at_charging_station")'
        ).fetchall()
        if row[1] != "period"
    }
    if set(profile_ids) != station_profile_ids:
        raise ValueError(
            "EV status and charging-station tables contain different vehicle-day profiles"
        )
    invalid_ids = [profile_id for profile_id in profile_ids if not re.fullmatch(r"\d+", profile_id)]
    if invalid_ids:
        raise ValueError(f"Unexpected EV profile identifiers: {invalid_ids}")
    if not profile_ids:
        raise ValueError("The EV status tables contain no profiles")
    return profile_ids


def _get_profile_metadata(
    connection: sqlite3.Connection,
    profile_ids: list[str],
) -> dict[str, dict[str, str | int]]:
    rows = connection.execute("""
        SELECT profile_id, veh_id, date, work_day
        FROM ev_metadata
        ORDER BY CAST(profile_id AS INTEGER)
    """).fetchall()
    metadata: dict[str, dict[str, str | int]] = {}
    for profile_id, vehicle_id, profile_date, work_day in rows:
        metadata[str(profile_id)] = {
            "veh_id": str(vehicle_id),
            "date": str(profile_date),
            "work_day": int(work_day),
        }

    missing = sorted(set(profile_ids) - metadata.keys())
    if missing:
        raise ValueError(f"Missing EV vehicle-day metadata for profiles: {missing}")
    profile_days = [
        (metadata[profile_id]["veh_id"], metadata[profile_id]["date"])
        for profile_id in profile_ids
    ]
    if len(profile_days) != len(set(profile_days)):
        raise ValueError("EV profile metadata contains duplicate vehicle-days")
    return metadata


def _read_profiles(
    connection: sqlite3.Connection,
    profile_ids: list[str],
    table_name: str,
    value_name: str,
) -> pd.DataFrame:
    selected_profiles = ", ".join(f'"{profile_id}"' for profile_id in profile_ids)
    query = f'SELECT period, {selected_profiles} FROM "{table_name}" ORDER BY period'
    profiles = pd.read_sql_query(query, connection)
    if profiles["period"].tolist() != list(range(1, PERIODS_PER_DAY + 1)):
        raise ValueError(
            f"Expected {value_name} periods 1-{PERIODS_PER_DAY}"
        )
    if profiles[profile_ids].isna().any().any():
        raise ValueError(f"Selected EV profiles contain missing {value_name} values")
    values = set(pd.unique(profiles[profile_ids].to_numpy().ravel()))
    allowed_values = {0, 1, 2} if value_name == "status" else {0, 1}
    if not values.issubset(allowed_values):
        raise ValueError(f"Unexpected {value_name} values: {sorted(values)}")
    return profiles


def _read_station_profiles(
    connection: sqlite3.Connection,
    profile_ids: list[str],
) -> pd.DataFrame:
    profiles = _read_profiles(
        connection,
        profile_ids,
        "ev_at_charging_station",
        "charging-station",
    )
    values = set(pd.unique(profiles[profile_ids].to_numpy().ravel()))
    if not values.issubset({0, 1}):
        raise ValueError(f"Unexpected charging-station values: {sorted(values)}")
    return profiles


def _validate_channel_equivalence(
    connection: sqlite3.Connection,
    profile_ids: list[str],
) -> None:
    selected_profiles = ", ".join(f'"{profile_id}"' for profile_id in profile_ids)
    query = (
        f"SELECT period, {selected_profiles} FROM {{table_name}} "
        "ORDER BY period"
    )
    ev1_status = connection.execute(
        query.format(table_name="ev1_status")
    ).fetchall()
    ev2_status = connection.execute(
        query.format(table_name="ev2_status")
    ).fetchall()
    if ev1_status != ev2_status:
        raise ValueError(
            "EV1 and EV2 status profiles differ; cannot create channel-neutral features"
        )


def _choose_vehicle_ids(
    profiles_by_vehicle: dict[str, list[str]],
    target_profile_count: int,
    random_seed: int,
) -> set[str]:
    vehicle_ids = random.Random(random_seed).sample(
        sorted(profiles_by_vehicle),
        len(profiles_by_vehicle),
    )
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for vehicle_id in vehicle_ids:
        profile_count = len(profiles_by_vehicle[vehicle_id])
        for current_count in sorted(reachable, reverse=True):
            new_count = current_count + profile_count
            if new_count <= target_profile_count and new_count not in reachable:
                reachable[new_count] = (*reachable[current_count], vehicle_id)
        if target_profile_count in reachable:
            return set(reachable[target_profile_count])
    raise ValueError(
        f"Cannot split whole vehicles to select exactly "
        f"{target_profile_count} vehicle-days"
    )


def _split_profiles_by_vehicle(
    profile_ids: list[str],
    vehicle_id_by_profile: dict[str, str],
) -> dict[str, list[str]]:
    profiles_by_vehicle: dict[str, list[str]] = {}
    for profile_id in profile_ids:
        profiles_by_vehicle.setdefault(vehicle_id_by_profile[profile_id], []).append(
            profile_id
        )

    profile_count = len(profile_ids)
    test_count = max(1, round(profile_count * 0.1))
    validation_count = max(1, round(profile_count * 0.1))
    if test_count + validation_count >= profile_count:
        raise ValueError(
            "Not enough vehicle-days remain for disjoint train, test, and validation splits"
        )

    test_vehicles = _choose_vehicle_ids(
        profiles_by_vehicle,
        test_count,
        RANDOM_SEED,
    )
    validation_candidates = {
        vehicle_id: profiles
        for vehicle_id, profiles in profiles_by_vehicle.items()
        if vehicle_id not in test_vehicles
    }
    validation_vehicles = _choose_vehicle_ids(
        validation_candidates,
        validation_count,
        RANDOM_SEED + 1,
    )
    training_vehicles = (
        set(profiles_by_vehicle) - test_vehicles - validation_vehicles
    )
    vehicle_ids_by_split = {
        "train": training_vehicles,
        "test": test_vehicles,
        "validation": validation_vehicles,
    }
    profiles_by_split = {
        split: [
            profile_id
            for profile_id in profile_ids
            if vehicle_id_by_profile[profile_id] in vehicle_ids
        ]
        for split, vehicle_ids in vehicle_ids_by_split.items()
    }
    expected_counts = {
        "train": profile_count - test_count - validation_count,
        "test": test_count,
        "validation": validation_count,
    }
    for split, expected_count in expected_counts.items():
        if len(profiles_by_split[split]) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} vehicle-days in {split}, "
                f"got {len(profiles_by_split[split])}"
            )
    return profiles_by_split


def _make_profile_features(
    profiles: pd.DataFrame,
    station_profiles: pd.DataFrame,
    profile_column: str,
    metadata: dict[str, str | int],
) -> pd.DataFrame:
    vehicle_id = str(metadata["veh_id"])
    profile_date = str(metadata["date"])
    work_day = int(metadata["work_day"])
    profile_id = f"{vehicle_id}-{profile_date}"
    feature_df = pd.DataFrame(
        {
            "profile_id": profile_id,
            "veh_id": vehicle_id,
            "household_id": vehicle_id,
            "date": profile_date,
            "timestep": profiles["period"].astype(int),
            "status": profiles[profile_column].astype(int),
            "work_day": work_day,
            "at_charging_station": station_profiles[profile_column].astype(int),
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
    feature_df = feature_df[leading_columns + [
        column for column in feature_df.columns if column not in leading_columns
    ]]
    return feature_df


def _write_chunk(
    profiles: list[pd.DataFrame],
    first_profile: int,
    output_dir: Path,
) -> None:
    last_profile = first_profile + len(profiles) - 1
    output_path = output_dir / f"ev_status_features_{first_profile}-{last_profile}.parquet"
    chunk = pd.concat(profiles, ignore_index=True)
    chunk.to_parquet(output_path, index=False)
    print(f"Wrote {output_path.name}: {len(profiles)} vehicle-days, {len(chunk)} rows")


def create_train_features() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        profile_ids = _get_profile_ids(connection)
        metadata = _get_profile_metadata(connection, profile_ids)
        _validate_channel_equivalence(connection, profile_ids)
        profiles = _read_profiles(
            connection,
            profile_ids,
            "ev1_status",
            "status",
        )
        station_profiles = _read_station_profiles(connection, profile_ids)

    selected_profiles = random.Random(RANDOM_SEED).sample(
        profile_ids,
        min(MAX_VEHICLE_DAYS, len(profile_ids)),
    )
    vehicle_id_by_profile = {
        profile_id: metadata[profile_id]["veh_id"]
        for profile_id in selected_profiles
    }
    profiles_by_split = _split_profiles_by_vehicle(
        selected_profiles,
        vehicle_id_by_profile,
    )
    vehicles_by_split = {
        split: {vehicle_id_by_profile[profile_id] for profile_id in split_profiles}
        for split, split_profiles in profiles_by_split.items()
    }

    for split, split_profiles in profiles_by_split.items():
        profile_features = [
            _make_profile_features(
                profiles,
                station_profiles,
                profile_id,
                metadata[profile_id],
            )
            for profile_id in split_profiles
        ]
        split_output_dir = OUTPUT_DIR / split
        split_output_dir.mkdir(parents=True, exist_ok=True)
        for output_path in split_output_dir.iterdir():
            if output_path.is_file() and CHUNK_NAME_PATTERN.fullmatch(output_path.name):
                output_path.unlink()

        for start in range(0, len(profile_features), PROFILES_PER_CHUNK):
            _write_chunk(
                profile_features[start : start + PROFILES_PER_CHUNK],
                start + 1,
                split_output_dir,
            )

        print(
            f"{split}: {len(split_profiles)} vehicle-days, "
            f"{len(vehicles_by_split[split])} vehicles"
        )


if __name__ == "__main__":
    create_train_features()
