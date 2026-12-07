import sqlite3

import pandas as pd

from models import train_selected_models
from training.features.feature_parquets.ev.longitudinal import (
    create_train_features as ev_features,
)
from training.features.feature_parquets.load.longitudinal import (
    create_train_features as load_features,
)
from training.tuning import pred_hypam_sweep
from training.tuning import pv_ev_hypam_sweep


def _insert_timeseries(connection, table, entity_id, date, values):
    connection.executemany(
        f'INSERT INTO "{table}" VALUES (?, ?, ?, ?)',
        [
            (entity_id, date, timestep, value)
            for timestep, value in enumerate(values, start=1)
        ],
    )


def _create_manifest(connection, rows):
    connection.execute("""
        CREATE TABLE longitudinal_profile_manifest (
            target TEXT,
            entity_id TEXT,
            profile_date TEXT,
            split TEXT,
            cutoff_date TEXT,
            runtime_household_id INTEGER,
            ev_num INTEGER,
            work_day INTEGER
        )
    """)
    connection.executemany(
        "INSERT INTO longitudinal_profile_manifest VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def test_load_longitudinal_features_use_manifest_train_profiles_only(
    tmp_path,
    monkeypatch,
):
    training_db = tmp_path / "training.db"
    staging_db = tmp_path / "ch.db"
    output_dir = tmp_path / "load" / "longitudinal"
    dates = ("2024-01-01", "2024-01-02", "2024-01-03")

    with sqlite3.connect(training_db) as connection:
        _create_manifest(
            connection,
            [
                ("load", "100", dates[0], "train", dates[2], None, None, None),
                ("load", "100", dates[1], "train", dates[2], None, None, None),
                ("load", "100", dates[2], "runtime", dates[2], 1, None, None),
            ],
        )
    with sqlite3.connect(staging_db) as connection:
        connection.execute(
            'CREATE TABLE load (timestamp_utc TEXT, period INTEGER, "100" REAL)'
        )
        for date_index, date in enumerate(dates):
            connection.executemany(
                'INSERT INTO load VALUES (?, ?, ?)',
                [
                    (f"{date} 00:00:00", timestep, float(timestep + date_index))
                    for timestep in range(1, 97)
                ],
            )

    monkeypatch.setattr(load_features, "DATABASE_PATH", training_db)
    monkeypatch.setattr(load_features, "CH_DATABASE_PATH", staging_db)
    monkeypatch.setattr(load_features, "OUTPUT_DIR", output_dir)

    load_features.create_train_features()

    path = output_dir / "entity-100" / "train" / "ch_load_features.parquet"
    frame = pd.read_parquet(path)
    assert len(frame) == 2 * 96
    assert set(frame["date"]) == set(dates[:2])
    assert frame["profile_id"].nunique() == 2
    assert "2024-01-03" not in set(frame["date"])
    assert frame[[f"month_{month}" for month in range(1, 13)]].sum(axis=1).eq(1).all()
    assert frame[[f"weekday_{day}" for day in range(7)]].sum(axis=1).eq(1).all()
    assert frame.loc[frame["timestep"] == 1, "y1"].tolist() == [2.0, 3.0]
    profile = frame.loc[frame["profile_id"] == frame["profile_id"].iloc[0]].copy()
    feature_columns = pred_hypam_sweep._get_feature_columns(profile)
    rebuilt = train_selected_models._rebuild_load_features(
        profile,
        feature_columns,
        "train",
    )
    pd.testing.assert_frame_equal(
        profile[feature_columns],
        rebuilt[feature_columns],
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=0.00051,
    )


def test_ev_longitudinal_features_preserve_station_and_calendar_features(
    tmp_path,
    monkeypatch,
):
    training_db = tmp_path / "training.db"
    staging_db = tmp_path / "psrc.db"
    output_dir = tmp_path / "ev" / "longitudinal"
    entity_id = "vehicle-1"
    dates = ("2024-01-01", "2024-01-02", "2024-01-03")

    with sqlite3.connect(training_db) as connection:
        _create_manifest(
            connection,
            [
                ("ev_status", entity_id, dates[0], "train", dates[2], None, 1, 1),
                ("ev_status", entity_id, dates[1], "train", dates[2], None, 1, 0),
                ("ev_status", entity_id, dates[2], "runtime", dates[2], 1, 1, 0),
            ],
        )
    with sqlite3.connect(staging_db) as connection:
        connection.execute(
            "CREATE TABLE ev_status (veh_id TEXT, date TEXT, period INTEGER, status INTEGER)"
        )
        connection.execute(
            "CREATE TABLE ev_at_charging_station "
            "(veh_id TEXT, date TEXT, period INTEGER, at_charging_station INTEGER)"
        )
        for date in dates:
            _insert_timeseries(
                connection,
                "ev_status",
                entity_id,
                date,
                [0] * 96,
            )
        _insert_timeseries(
            connection,
            "ev_at_charging_station",
            entity_id,
            dates[0],
            [0] * 96,
        )

    monkeypatch.setattr(ev_features, "DATABASE_PATH", training_db)
    monkeypatch.setattr(ev_features, "PSRC_DATABASE_PATH", staging_db)
    monkeypatch.setattr(ev_features, "OUTPUT_DIR", output_dir)

    ev_features.create_train_features()

    path = output_dir / "entity-vehicle-1" / "train" / "ev_status_features.parquet"
    frame = pd.read_parquet(path)
    assert len(frame) == 2 * 96
    assert set(frame["date"]) == set(dates[:2])
    assert frame["profile_id"].nunique() == 2
    assert frame["work_day"].nunique() == 2
    assert frame["at_charging_station"].eq(0).all()
    assert "station_y1" in frame
    assert "y1" in frame
    assert frame[[f"month_{month}" for month in range(1, 13)]].sum(axis=1).eq(1).all()
    assert frame[[f"weekday_{day}" for day in range(7)]].sum(axis=1).eq(1).all()

    status_columns = pv_ev_hypam_sweep._get_feature_columns(frame, "ev")
    status_rebuilt = pv_ev_hypam_sweep._build_runtime_feature_frame(
        "ev",
        frame,
        status_columns,
        "train",
    )
    pd.testing.assert_frame_equal(
        frame[status_columns],
        status_rebuilt[status_columns],
        check_dtype=False,
    )
    station_columns = pv_ev_hypam_sweep._get_feature_columns(frame, "ev_station")
    station_rebuilt = pv_ev_hypam_sweep._build_runtime_feature_frame(
        "ev_station",
        frame,
        station_columns,
        "train",
    )
    pd.testing.assert_frame_equal(
        frame[station_columns],
        station_rebuilt[station_columns],
        check_dtype=False,
    )
