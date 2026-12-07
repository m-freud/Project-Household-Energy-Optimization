import sqlite3

import pytest

from src.ingestion.external_data import create_longitudinal_training_manifest as manifest


def _create_database(path, statements):
    with sqlite3.connect(path) as connection:
        for statement in statements:
            connection.execute(statement)


def test_manifest_contains_only_profiles_before_runtime_cutoff(tmp_path, monkeypatch):
    training_db = tmp_path / "training.db"
    ch_db = tmp_path / "ch.db"
    psrc_db = tmp_path / "psrc.db"
    runtime_db = tmp_path / "runtime.db"

    _create_database(
        training_db,
        ["CREATE TABLE keep_me (value INTEGER)", "INSERT INTO keep_me VALUES (1)"],
    )
    with sqlite3.connect(ch_db) as connection:
        connection.execute(
            'CREATE TABLE load (timestamp_utc TEXT, period INTEGER, "100" REAL)'
        )
        connection.execute(
            "CREATE TABLE base_load_metadata (household_id TEXT, date TEXT)"
        )
        for date in ("2024-01-01", "2024-01-02", "2024-01-03"):
            connection.executemany(
                'INSERT INTO load VALUES (?, ?, ?)',
                [
                    (f"{date} 00:00:00", period, 0.5)
                    for period in range(1, manifest.PERIODS_PER_DAY + 1)
                ],
            )
            connection.execute(
                "INSERT INTO base_load_metadata VALUES (?, ?)",
                ("100", date),
            )

    with sqlite3.connect(psrc_db) as connection:
        connection.execute(
            "CREATE TABLE ev_metadata (veh_id TEXT, date TEXT, work_day INTEGER)"
        )
        connection.execute(
            "CREATE TABLE ev_status (veh_id TEXT, date TEXT, period INTEGER, status INTEGER)"
        )
        connection.execute(
            "CREATE TABLE ev_at_charging_station "
            "(veh_id TEXT, date TEXT, period INTEGER, at_charging_station INTEGER)"
        )
        for veh_id in ("vehicle-1", "vehicle-2"):
            for date in ("2024-01-01", "2024-01-02", "2024-01-03"):
                connection.execute(
                    "INSERT INTO ev_metadata VALUES (?, ?, 0)",
                    (veh_id, date),
                )
                connection.executemany(
                    "INSERT INTO ev_status VALUES (?, ?, ?, 0)",
                    [
                        (veh_id, date, period)
                        for period in range(1, manifest.PERIODS_PER_DAY + 1)
                    ],
                )

    with sqlite3.connect(runtime_db) as connection:
        connection.execute(
            "CREATE TABLE runtime_load_profiles "
            "(household_id INTEGER, source_household_id TEXT, date TEXT)"
        )
        connection.execute(
            "INSERT INTO runtime_load_profiles VALUES (1, '100', '2024-01-02')"
        )
        connection.execute(
            "CREATE TABLE psrc_runtime_profiles "
            "(ev_num INTEGER, household_id INTEGER, veh_id TEXT, date TEXT, work_day INTEGER)"
        )
        connection.executemany(
            "INSERT INTO psrc_runtime_profiles VALUES (?, 1, ?, '2024-01-02', 0)",
            [(1, "vehicle-1"), (2, "vehicle-2")],
        )

    monkeypatch.setattr(manifest, "TRAINING_DB", training_db)
    monkeypatch.setattr(manifest, "CH_LOADS_DB", ch_db)
    monkeypatch.setattr(manifest, "PSRC_DB", psrc_db)
    monkeypatch.setattr(manifest, "SOURCE_RUNTIME_DB", runtime_db)
    monkeypatch.setattr(manifest, "RUNTIME_HOUSEHOLDS_PER_CHANNEL", 1)
    monkeypatch.setattr(manifest, "RUNTIME_DAYS_PER_ENTITY", 1)

    manifest.create_manifest()

    with sqlite3.connect(training_db) as connection:
        rows = connection.execute(
            """
            SELECT target, entity_id, profile_date, split, cutoff_date,
                   runtime_household_id, ev_num
            FROM longitudinal_profile_manifest
            ORDER BY target, entity_id, profile_date
            """
        ).fetchall()
        assert connection.execute("SELECT value FROM keep_me").fetchone() == (1,)

    assert rows == [
        ("ev_status", "vehicle-1", "2024-01-01", "train", "2024-01-02", None, 1),
        ("ev_status", "vehicle-1", "2024-01-02", "runtime", "2024-01-02", 1, 1),
        ("ev_status", "vehicle-2", "2024-01-01", "train", "2024-01-02", None, 2),
        ("ev_status", "vehicle-2", "2024-01-02", "runtime", "2024-01-02", 1, 2),
        ("load", "100", "2024-01-01", "train", "2024-01-02", None, None),
        ("load", "100", "2024-01-02", "runtime", "2024-01-02", 1, None),
    ]


def test_load_runtime_mapping_requires_25_households_per_source(tmp_path, monkeypatch):
    runtime_db = tmp_path / "runtime.db"
    with sqlite3.connect(runtime_db) as connection:
        connection.execute(
            "CREATE TABLE runtime_load_profiles "
            "(household_id INTEGER, source_household_id TEXT, date TEXT)"
        )
        connection.executemany(
            "INSERT INTO runtime_load_profiles VALUES (?, '100', ?)",
            [(household_id, f"2024-01-{household_id:02d}") for household_id in range(1, 3)],
        )

    monkeypatch.setattr(manifest, "RUNTIME_HOUSEHOLDS_PER_CHANNEL", 2)
    monkeypatch.setattr(manifest, "RUNTIME_DAYS_PER_ENTITY", 1)

    with sqlite3.connect(":memory:") as connection:
        connection.execute("ATTACH DATABASE ? AS runtime", (str(runtime_db),))
        with pytest.raises(ValueError, match="exactly 2 CH source households"):
            manifest._read_runtime_load_profiles(connection)
