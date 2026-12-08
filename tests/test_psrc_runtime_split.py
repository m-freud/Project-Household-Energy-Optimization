import sqlite3
from datetime import date, timedelta

import pytest

from src.ingestion.external_data import create_replacement_db
from src.ingestion.external_data import create_training_tables


def test_psrc_runtime_selection_uses_twenty_distinct_vehicles_and_latest_days():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE ev_metadata (veh_id TEXT NOT NULL, date TEXT NOT NULL)"
    )
    first_date = date(2020, 1, 1)
    for vehicle_number in range(20):
        connection.executemany(
            "INSERT INTO ev_metadata (veh_id, date) VALUES (?, ?)",
            [
                (
                    f"vehicle_{vehicle_number:02}",
                    (first_date + timedelta(days=day_number)).isoformat(),
                )
                for day_number in range(180)
            ],
        )

    selected = create_replacement_db._select_psrc_runtime_profiles(connection)

    assert len(selected[1]) == len(selected[2]) == 250
    ev1_vehicles = {vehicle_id for vehicle_id, _ in selected[1]}
    ev2_vehicles = {vehicle_id for vehicle_id, _ in selected[2]}
    assert len(ev1_vehicles) == len(ev2_vehicles) == 10
    assert ev1_vehicles.isdisjoint(ev2_vehicles)
    for profiles in selected.values():
        by_vehicle = {}
        for vehicle_id, day in profiles:
            by_vehicle.setdefault(vehicle_id, set()).add(day)
        assert all(len(days) == 25 for days in by_vehicle.values())
        assert all(
            min(days) == "2020-06-04" and max(days) == "2020-06-28"
            for days in by_vehicle.values()
        )

    assert selected == create_replacement_db._select_psrc_runtime_profiles(
        connection
    )
    connection.close()


def test_psrc_runtime_reader_accepts_four_states_and_checks_station_flags():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE ev_status (veh_id TEXT, date TEXT, period INTEGER, status INTEGER)"
    )
    connection.execute(
        "CREATE TABLE ev_metadata (veh_id TEXT, date TEXT, work_day INTEGER)"
    )
    connection.execute(
        "CREATE TABLE ev_at_charging_station "
        "(veh_id TEXT, date TEXT, period INTEGER, at_charging_station INTEGER)"
    )
    connection.execute(
        "CREATE TABLE ev_distances (veh_id TEXT, date TEXT, dist_km REAL)"
    )
    connection.execute(
        "INSERT INTO ev_metadata VALUES ('vehicle_1', '2020-01-01', 1)"
    )
    connection.executemany(
        "INSERT INTO ev_status VALUES ('vehicle_1', '2020-01-01', ?, ?)",
        [(period, period % 4) for period in range(1, 97)],
    )
    connection.executemany(
        "INSERT INTO ev_at_charging_station VALUES ('vehicle_1', '2020-01-01', ?, ?)",
        [(period, int(period % 4 == 3)) for period in range(1, 97)],
    )
    connection.execute(
        "INSERT INTO ev_distances VALUES ('vehicle_1', '2020-01-01', 12.5)"
    )

    status, at_station, distance, work_day = create_replacement_db._read_psrc_day(
        connection, "vehicle_1", "2020-01-01"
    )

    assert status == [period % 4 for period in range(1, 97)]
    assert sum(value == 2 for value in status) == 24
    assert sum(value == 3 for value in status) == 24
    assert at_station == [int(period % 4 == 3) for period in range(1, 97)]
    assert distance == 12.5
    assert work_day
    connection.close()


def test_psrc_runtime_selection_requires_twenty_eligible_vehicles():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE ev_metadata (veh_id TEXT NOT NULL, date TEXT NOT NULL)"
    )
    connection.executemany(
        "INSERT INTO ev_metadata (veh_id, date) VALUES (?, ?)",
        [(f"vehicle_{i}", f"2020-01-{day:02}") for i in range(19) for day in range(1, 26)],
    )

    with pytest.raises(RuntimeError, match="need 20"):
        create_replacement_db._select_psrc_runtime_profiles(connection)
    connection.close()


def test_pv_training_profiles_keep_pool_filtering_and_period_shifts(
    tmp_path,
    monkeypatch,
):
    pv_path = tmp_path / "pv.db"
    training_path = tmp_path / "training.db"
    with sqlite3.connect(pv_path) as connection:
        connection.execute("""
            CREATE TABLE pv_gen (
                timestamp_utc TEXT,
                period INTEGER,
                residential1 REAL,
                residential3 REAL,
                residential4 REAL
            )
        """)
        connection.execute("""
            CREATE TABLE pv_gen_pool (
                household_id TEXT,
                date TEXT,
                shift_periods INTEGER
            )
        """)
        connection.executemany(
            "INSERT INTO pv_gen_pool VALUES (?, ?, ?)",
            [
                ("residential1", "2017-01-01", 1),
                ("residential4", "2017-01-02", -1),
            ],
        )
        for day in ("2017-01-01", "2017-01-02"):
            connection.executemany(
                "INSERT INTO pv_gen VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        f"{day} {period:02}:00:00",
                        period,
                        float(period),
                        float(period * 3),
                        float(period * 10),
                    )
                    for period in range(1, 97)
                ],
            )

    monkeypatch.setattr(create_training_tables, "DE_PV_DB", pv_path)
    with sqlite3.connect(training_path) as connection:
        create_training_tables.create_pv_gen_table(connection)

    with sqlite3.connect(training_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM pv_gen").fetchone()[0] == 192
        first_day_start = connection.execute(
            "SELECT residential1, residential4 FROM pv_gen "
            "WHERE timestamp_utc = '2017-01-01 01:00:00'"
        ).fetchone()
        second_day_start = connection.execute(
            "SELECT residential1, residential4 FROM pv_gen "
            "WHERE timestamp_utc = '2017-01-02 01:00:00'"
        ).fetchone()
        second_day_end = connection.execute(
            "SELECT residential4 FROM pv_gen "
            "WHERE timestamp_utc = '2017-01-02 96:00:00'"
        ).fetchone()
        assert first_day_start == (0.0, None)
        assert second_day_start == (None, 16.0)
        assert second_day_end == (0.0,)


def test_psrc_training_profiles_exclude_runtime_and_represent_each_vehicle(
    tmp_path,
    monkeypatch,
):
    psrc_path = tmp_path / "psrc.db"
    runtime_path = tmp_path / "runtime.db"
    training_path = tmp_path / "training.db"

    with sqlite3.connect(psrc_path) as connection:
        connection.execute("""
            CREATE TABLE ev_metadata (
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                work_day INTEGER NOT NULL,
                timesteps_at_station INTEGER NOT NULL,
                PRIMARY KEY (veh_id, date)
            )
        """)
        connection.execute("""
            CREATE TABLE ev_status (
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                period INTEGER NOT NULL,
                status INTEGER NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE ev_at_charging_station (
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                period INTEGER NOT NULL,
                at_charging_station INTEGER NOT NULL
            )
        """)
        for vehicle_number in range(5):
            vehicle_id = f"vehicle_{vehicle_number}"
            for day_number in range(3):
                day = f"2020-01-{day_number + 1:02}"
                work_day = int(day_number % 2 == 0)
                connection.execute(
                    """
                    INSERT INTO ev_metadata
                        (veh_id, date, work_day, timesteps_at_station)
                    VALUES (?, ?, ?, ?)
                    """,
                    (vehicle_id, day, work_day, 24 if work_day else 0),
                )
                connection.executemany(
                    "INSERT INTO ev_status (veh_id, date, period, status) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (
                            vehicle_id,
                            day,
                            period,
                            period % 4 if work_day else period % 3,
                        )
                        for period in range(1, 97)
                    ],
                )
                if work_day:
                    connection.executemany(
                        """
                        INSERT INTO ev_at_charging_station
                            (veh_id, date, period, at_charging_station)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (vehicle_id, day, period, int(period % 4 == 3))
                            for period in range(1, 97)
                        ],
                    )

    with sqlite3.connect(runtime_path) as connection:
        connection.execute("""
            CREATE TABLE psrc_runtime_profiles (
                ev_num INTEGER,
                household_id INTEGER,
                veh_id TEXT,
                date TEXT,
                work_day INTEGER
            )
        """)
        connection.execute(
            "INSERT INTO psrc_runtime_profiles VALUES (1, 1, 'vehicle_0', "
            "'2020-01-01', 0)"
        )

    monkeypatch.setattr(create_training_tables, "PSRC_DB", psrc_path)
    monkeypatch.setattr(create_training_tables, "SOURCE_RUNTIME_DB", runtime_path)
    monkeypatch.setattr(create_training_tables, "PSRC_TRAINING_PROFILE_LIMIT", 5)

    with sqlite3.connect(training_path) as connection:
        create_training_tables.create_psrc_ev_status_tables(connection)

    with sqlite3.connect(training_path) as connection:
        profile_columns = [
            row[1]
            for row in connection.execute('PRAGMA table_info("ev1_status")')
            if row[1] != "period"
        ]
        assert profile_columns == ["1", "2", "3", "4", "5"]
        training_vehicles = {
            row[0] for row in connection.execute("SELECT DISTINCT veh_id FROM ev_metadata")
        }
        assert training_vehicles == {
            "vehicle_1",
            "vehicle_2",
            "vehicle_3",
            "vehicle_4",
        }
        assert "vehicle_0" not in training_vehicles
        assert connection.execute("SELECT COUNT(*) FROM ev1_status").fetchone()[0] == 96
        assert connection.execute("SELECT COUNT(*) FROM ev2_status").fetchone()[0] == 96
        assert connection.execute(
            "SELECT COUNT(*) FROM ev_at_charging_station"
        ).fetchone()[0] == 96
        for profile_id, work_day in connection.execute(
            "SELECT profile_id, work_day FROM ev_metadata"
        ):
            profile_statuses = [
                row[0]
                for row in connection.execute(
                    f'SELECT "{profile_id}" FROM ev1_status ORDER BY period'
                )
            ]
            assert set(profile_statuses).issubset({0, 1, 2, 3})
            assert (3 in profile_statuses) == bool(work_day)
            assert 2 in profile_statuses
        metadata = connection.execute(
            "SELECT work_day, time_at_station FROM ev_metadata"
        ).fetchall()
        assert all(
            time_at_station == (6.0 if work_day else 0.0)
            for work_day, time_at_station in metadata
        )
        assert connection.execute(
            "SELECT COUNT(*) FROM ev_metadata WHERE work_day = 0"
        ).fetchone()[0] > 0
        station_table_columns = {
            row[1] for row in connection.execute('PRAGMA table_info("ev_at_charging_station")')
        }
        assert "period" in station_table_columns
        assert not {"ev1_persons", "ev2_persons"} & {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
