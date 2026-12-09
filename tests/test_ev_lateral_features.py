import sqlite3

import pandas as pd
import pytest

from training.features.feature_parquets.ev.lateral import create_train_features
from training.tuning import pv_ev_hypam_sweep


def _create_training_database(path):
    profile_ids = ("1", "2", "3")
    profile_columns = ", ".join(f'"{profile_id}" INTEGER' for profile_id in profile_ids)
    with sqlite3.connect(path) as connection:
        for table_name in ("ev1_status", "ev2_status"):
            connection.execute(
                f'CREATE TABLE "{table_name}" ("period" INTEGER, {profile_columns})'
            )
            connection.executemany(
                f'INSERT INTO "{table_name}" VALUES (?, ?, ?, ?)',
                [
                    (
                        period,
                        (
                            0
                            if period <= 20
                            else 1
                            if period <= 40
                            else 3
                            if period <= 60
                            else 2
                        ),
                        int(30 <= period <= 40),
                        1 if period <= 50 else 3,
                    )
                    for period in range(1, 97)
                ],
            )
        connection.execute(
            f'CREATE TABLE ev_at_charging_station ("period" INTEGER, {profile_columns})'
        )
        connection.executemany(
            'INSERT INTO ev_at_charging_station VALUES (?, ?, ?, ?)',
            [
                (period, int(40 < period <= 60), 0, int(period > 50))
                for period in range(1, 97)
            ],
        )
        connection.execute("""
            CREATE TABLE ev_metadata (
                profile_id TEXT PRIMARY KEY,
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                work_day INTEGER NOT NULL,
                time_at_station REAL NOT NULL
            )
        """)
        metadata = [
            (
                profile_id,
                f"veh-{profile_id}",
                f"2023-01-0{profile_id}",
                int(profile_id != "2"),
                {"1": 5.0, "2": 0.0, "3": 11.5}[profile_id],
            )
            for profile_id in profile_ids
        ]
        connection.executemany(
            "INSERT INTO ev_metadata VALUES (?, ?, ?, ?, ?)",
            metadata,
        )


def test_ev_lateral_generation_writes_vehicle_day_splits(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "training.db"
    output_dir = tmp_path / "ev" / "lateral"
    _create_training_database(database_path)
    monkeypatch.setattr(create_train_features, "DATABASE_PATH", database_path)
    monkeypatch.setattr(create_train_features, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(create_train_features, "MAX_VEHICLE_DAYS", 3)

    create_train_features.create_train_features()

    profiles_by_split = {}
    labels = set()
    for split in ("train", "test", "validation"):
        parquet_path = output_dir / split / "ev_status_features_1-1.parquet"
        assert parquet_path.is_file()
        frame = pd.read_parquet(parquet_path)
        assert len(frame) == create_train_features.PERIODS_PER_DAY
        assert frame["profile_id"].nunique() == 1
        assert frame["veh_id"].nunique() == 1
        assert "ev_key" not in frame
        assert "at_charging_station" not in frame
        assert "station_y1" not in frame
        assert frame["y1"].isin([-1, 0, 1, 2, 3]).all()
        labels.update(frame.loc[frame["y1"] != -1, "y1"].astype(int))
        assert frame["work_day"].nunique() == 1
        assert frame[[f"month_{month}" for month in range(1, 13)]].sum(axis=1).eq(1).all()
        assert frame[[f"weekday_{day}" for day in range(7)]].sum(axis=1).eq(1).all()
        status_columns = pv_ev_hypam_sweep._get_feature_columns(frame, "ev")
        status_rebuilt = pv_ev_hypam_sweep._build_runtime_feature_frame(
            "ev",
            frame,
            status_columns,
            split,
        )
        pd.testing.assert_frame_equal(
            frame[status_columns],
            status_rebuilt[status_columns],
            check_dtype=False,
        )
        profiles_by_split[split] = set(frame["veh_id"])

    assert labels == {0, 1, 2, 3}
    assert profiles_by_split["train"].isdisjoint(profiles_by_split["test"])
    assert profiles_by_split["train"].isdisjoint(profiles_by_split["validation"])
    assert profiles_by_split["test"].isdisjoint(profiles_by_split["validation"])


def test_ev_lateral_generation_rejects_non_equivalent_status_tables(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "training.db"
    _create_training_database(database_path)
    with sqlite3.connect(database_path) as connection:
        connection.execute('UPDATE ev2_status SET "2" = 2 WHERE period = 1')

    monkeypatch.setattr(create_train_features, "DATABASE_PATH", database_path)
    monkeypatch.setattr(create_train_features, "OUTPUT_DIR", tmp_path / "features")

    with pytest.raises(ValueError, match="status profiles differ"):
        create_train_features.create_train_features()


def test_ev_lateral_generation_rejects_station_flag_not_matching_state_three(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "training.db"
    _create_training_database(database_path)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            'UPDATE ev_at_charging_station SET "2" = 1 WHERE period = 45'
        )

    monkeypatch.setattr(create_train_features, "DATABASE_PATH", database_path)
    monkeypatch.setattr(create_train_features, "OUTPUT_DIR", tmp_path / "features")

    with pytest.raises(ValueError, match="must match EV status state 3"):
        create_train_features.create_train_features()
