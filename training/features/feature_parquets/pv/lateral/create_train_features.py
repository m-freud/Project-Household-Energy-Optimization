import random
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[5]
OUTPUT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "sqlite" / "source_runtime_training.db"
PERIODS_PER_DAY = 96
PROFILES_PER_CHUNK = 100
RANDOM_SEED = 42
RUNTIME_RESERVED_PLAYER = "residential3"
TARGET_OFFSETS = tuple(range(1, PERIODS_PER_DAY))
CHUNK_NAME_PATTERN = re.compile(r"de_pv_features_\d+-\d+\.parquet")

sys.path.insert(0, str(ROOT_DIR))

from training.features.pv_gen_features import _add_pv_gen_features  # noqa: E402
from training.features.feature_parquets._calendar_features import (  # noqa: E402
    _add_calendar_features,
)


def _get_player_columns(connection: sqlite3.Connection) -> list[str]:
    columns = [
        row[1]
        for row in connection.execute('PRAGMA table_info("pv_gen")').fetchall()
        if row[1] not in {"timestamp_utc", "period"}
    ]
    invalid_columns = [column for column in columns if not re.fullmatch(r"[A-Za-z0-9_]+", column)]
    if invalid_columns:
        raise ValueError(f"Unexpected player columns in pv_gen table: {invalid_columns}")
    if not columns:
        raise ValueError("The pv_gen table contains no PV player columns")
    return columns


def _get_dates(connection: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in connection.execute(
            """
            SELECT substr(timestamp_utc, 1, 10)
            FROM pv_gen
            GROUP BY substr(timestamp_utc, 1, 10)
            ORDER BY substr(timestamp_utc, 1, 10)
            """
        ).fetchall()
    ]


def _read_day(
    connection: sqlite3.Connection,
    date: str,
    household_ids: list[str],
) -> pd.DataFrame | None:
    selected_players = ", ".join(f'"{household_id}"' for household_id in household_ids)
    day = pd.read_sql_query(
        f"""
        SELECT period, {selected_players}
        FROM pv_gen
        WHERE substr(timestamp_utc, 1, 10) = ?
        ORDER BY period
        """,
        connection,
        params=(date,),
    )
    if day["period"].tolist() != list(range(1, PERIODS_PER_DAY + 1)):
        return None
    return day


def _get_available_profiles(
    connection: sqlite3.Connection,
    dates: list[str],
    player_columns: list[str],
) -> list[tuple[str, str]]:
    available_profiles: list[tuple[str, str]] = []
    for date in dates:
        day = _read_day(connection, date, player_columns)
        if day is None:
            continue
        available_profiles.extend(
            (household_id, date)
            for household_id in player_columns
            if not day[household_id].isna().any()
        )
    return available_profiles


def _split_profiles_by_player(
    available_profiles: list[tuple[str, str]],
    player_columns: list[str],
) -> dict[str, list[tuple[str, str]]]:
    training_players = sorted(
        player for player in player_columns if player != RUNTIME_RESERVED_PLAYER
    )
    if len(training_players) != 3:
        raise ValueError(
            "Expected exactly three non-runtime PV systems for a 2-train/1-holdout "
            f"split; found {len(training_players)}: {training_players}"
        )

    shuffled_players = random.Random(RANDOM_SEED).sample(training_players, 3)
    train_players = set(shuffled_players[:2])
    holdout_player = shuffled_players[2]
    train_profiles = [
        profile for profile in available_profiles if profile[0] in train_players
    ]
    holdout_profiles = [
        profile for profile in available_profiles if profile[0] == holdout_player
    ]
    if not train_profiles:
        raise ValueError("No complete profile-days are available for the PV training systems")
    if len(holdout_profiles) < 2:
        raise ValueError(
            f"PV holdout system {holdout_player} needs at least two complete "
            "profile-days to create test and validation splits"
        )

    shuffled_holdout_profiles = random.Random(RANDOM_SEED + 1).sample(
        holdout_profiles,
        len(holdout_profiles),
    )
    test_count = len(shuffled_holdout_profiles) // 2
    test_profiles = shuffled_holdout_profiles[:test_count]
    validation_profiles = shuffled_holdout_profiles[test_count:]
    return {
        "train": train_profiles,
        "test": test_profiles,
        "validation": validation_profiles,
    }


def _make_daily_features(
    day: pd.DataFrame,
    date: str,
    household_ids: list[str],
) -> pd.DataFrame:
    feature_df = day[["period", *household_ids]].melt(
        id_vars=["period"],
        var_name="household_id",
        value_name="pv_gen",
    )
    feature_df = feature_df.rename(columns={"period": "timestep"})
    feature_df["date"] = date
    feature_df["profile_id"] = feature_df["household_id"] + "-" + date
    feature_df["pv_gen"] = feature_df["pv_gen"].astype(float)
    feature_df = feature_df.sort_values(
        ["household_id", "timestep"]
    ).reset_index(drop=True)

    group_cols = ("household_id", "date")
    feature_df = _add_pv_gen_features(
        feature_df,
        group_cols=group_cols,
        target_fill_value=-1.0,
    )
    feature_df = _add_calendar_features(feature_df, date)
    grouped_values = feature_df.groupby(list(group_cols))["pv_gen"]
    target_features = {
        f"y{offset}": grouped_values.shift(-offset).fillna(-1.0).astype(float)
        for offset in TARGET_OFFSETS
    }
    feature_df = pd.concat(
        [feature_df, pd.DataFrame(target_features, index=feature_df.index)],
        axis=1,
    )

    leading_columns = ["profile_id", "household_id", "date", "timestep", "pv_gen"]
    feature_df = feature_df[leading_columns + [
        column for column in feature_df.columns if column not in leading_columns
    ]]
    float_columns = feature_df.select_dtypes(include="floating").columns
    feature_df[float_columns] = feature_df[float_columns].round(3)
    return feature_df


def _write_chunk(
    profiles: list[pd.DataFrame],
    first_profile: int,
    output_dir: Path,
) -> None:
    last_profile = first_profile + len(profiles) - 1
    output_path = output_dir / f"de_pv_features_{first_profile}-{last_profile}.parquet"
    chunk = pd.concat(profiles, ignore_index=True)
    chunk.to_parquet(output_path, index=False)
    print(f"Wrote {output_path.name}: {len(profiles)} profiles, {len(chunk)} rows")


def create_train_features() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        player_columns = _get_player_columns(connection)
        dates = _get_dates(connection)
        available_profiles = _get_available_profiles(connection, dates, player_columns)
        selected_by_split = _split_profiles_by_player(
            available_profiles,
            player_columns,
        )
        if not any(selected_by_split.values()):
            raise ValueError("No complete pool-filtered PV profile-days are available")

        for split, selected_profiles in selected_by_split.items():
            selected_by_date: dict[str, list[str]] = {}
            for household_id, date in selected_profiles:
                selected_by_date.setdefault(date, []).append(household_id)

            feature_by_profile: dict[tuple[str, str], pd.DataFrame] = {}
            for date, selected_players in selected_by_date.items():
                day = _read_day(connection, date, selected_players)
                if day is None or day[selected_players].isna().any().any():
                    raise ValueError(
                        f"Selected {split} PV profiles are incomplete for {date}"
                    )
                daily_features = _make_daily_features(day, date, selected_players)
                for household_id, profile in daily_features.groupby(
                    "household_id",
                    sort=False,
                ):
                    feature_by_profile[(household_id, date)] = profile.reset_index(
                        drop=True
                    )

            split_output_dir = OUTPUT_DIR / split
            split_output_dir.mkdir(parents=True, exist_ok=True)
            ordered_profiles = [
                feature_by_profile[profile] for profile in selected_profiles
            ]
            for start in range(0, len(ordered_profiles), PROFILES_PER_CHUNK):
                _write_chunk(
                    ordered_profiles[start : start + PROFILES_PER_CHUNK],
                    start + 1,
                    split_output_dir,
                )

            for output_path in split_output_dir.iterdir():
                if (
                    output_path.is_file()
                    and CHUNK_NAME_PATTERN.fullmatch(output_path.name)
                ):
                    match = re.fullmatch(
                        r"de_pv_features_(\d+)-(\d+)\.parquet",
                        output_path.name,
                    )
                    if match and int(match.group(2)) > len(ordered_profiles):
                        output_path.unlink()
            print(f"{split}: {len(ordered_profiles)} profile-days")


if __name__ == "__main__":
    create_train_features()