import sqlite3
from datetime import date, timedelta

from src.ingestion.external_data import create_training_tables
from src.ingestion.external_data.create_replacement_db import load_pool_by_cp


def _create_load_candidate_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute("""
        CREATE TABLE runtime_pool_by_cp (
            init_cp REAL,
            household_id TEXT,
            date TEXT
        )
    """)
    connection.execute("""
        CREATE TABLE base_load_pool (
            household_id TEXT,
            date TEXT,
            max_load REAL
        )
    """)
    source_allocations = [
        (25, 0, 0),
        (25, 0, 0),
        (25, 0, 0),
        (25, 0, 0),
        (25, 0, 0),
        (25, 0, 0),
        (2, 23, 0),
        (0, 25, 0),
        (0, 25, 0),
        (0, 7, 18),
    ]
    first_date = date(2020, 1, 1)
    for source_number, counts in enumerate(source_allocations):
        source_id = f"source_{source_number:02}"
        connection.execute(
            "INSERT INTO runtime_pool_by_cp VALUES (?, ?, ?)",
            (3.45, source_id, "2020-01-01"),
        )
        day_number = 0
        for count, max_load in zip(counts, (3.0, 5.0, 8.0)):
            for _ in range(count):
                day = first_date + timedelta(days=day_number)
                connection.execute(
                    "INSERT INTO base_load_pool VALUES (?, ?, ?)",
                    (source_id, day.isoformat(), max_load),
                )
                day_number += 1

    return connection


def test_load_runtime_selection_uses_ten_sources_and_preserves_cp_counts():
    connection = _create_load_candidate_database()
    initial_cps = {
        household_id: cp
        for household_id, cp in enumerate(
            [3.45] * 152 + [6.9] * 80 + [10.35] * 18,
            start=1,
        )
    }

    selected = load_pool_by_cp(connection, initial_cps)

    assert {len(profiles) for profiles in selected.values()} == {152, 80, 18}
    source_ids = {
        source_id
        for profiles in selected.values()
        for source_id, _ in profiles
    }
    assert len(source_ids) == 10
    profiles_per_source = {}
    for profiles in selected.values():
        for source_id, _ in profiles:
            profiles_per_source[source_id] = (
                profiles_per_source.get(source_id, 0) + 1
            )
    assert set(profiles_per_source.values()) == {25}

    cp_ranges = {
        3.45: (2.3, 3.45),
        6.9: (3.45, 6.9),
        10.35: (6.9, 10.35),
    }
    for cp, profiles in selected.items():
        minimum, maximum = cp_ranges[cp]
        for source_id, selected_date in profiles:
            max_load = connection.execute(
                "SELECT max_load FROM base_load_pool "
                "WHERE household_id = ? AND date = ?",
                (source_id, selected_date),
            ).fetchone()[0]
            assert minimum < max_load <= maximum

    assert selected == load_pool_by_cp(connection, initial_cps)
    connection.close()


def test_load_runtime_selection_fails_when_cp_quotas_are_unavailable():
    connection = _create_load_candidate_database()
    connection.execute("UPDATE base_load_pool SET max_load = 5.0")
    initial_cps = {
        household_id: cp
        for household_id, cp in enumerate(
            [3.45] * 152 + [6.9] * 80 + [10.35] * 18,
            start=1,
        )
    }

    try:
        load_pool_by_cp(connection, initial_cps)
    except RuntimeError as error:
        assert "preserving CP counts" in str(error)
    else:
        raise AssertionError("Expected CP-infeasible load candidates to fail")
    finally:
        connection.close()


def test_load_training_excludes_only_the_ten_runtime_sources(
    tmp_path,
    monkeypatch,
):
    ch_path = tmp_path / "ch.db"
    runtime_path = tmp_path / "runtime.db"
    household_columns = ", ".join(
        f'"{household_id}" REAL' for household_id in range(1, 82)
    )
    with sqlite3.connect(ch_path) as connection:
        connection.execute(
            f'CREATE TABLE load (timestamp_utc TEXT, period INTEGER, {household_columns})'
        )
        connection.execute("""
            CREATE TABLE runtime_pool_by_cp (
                init_cp REAL,
                household_id TEXT,
                date TEXT
            )
        """)
        connection.executemany(
            "INSERT INTO runtime_pool_by_cp VALUES (3.45, ?, '2020-01-01')",
            [(str(household_id),) for household_id in range(1, 41)],
        )

    with sqlite3.connect(runtime_path) as connection:
        connection.execute("""
            CREATE TABLE runtime_load_profiles (
                household_id INTEGER PRIMARY KEY,
                source_household_id TEXT NOT NULL,
                date TEXT NOT NULL,
                init_cp REAL NOT NULL
            )
        """)
        connection.executemany(
            "INSERT INTO runtime_load_profiles VALUES (?, ?, ?, 3.45)",
            [
                (player_id, str((player_id - 1) // 25 + 1), f"2020-01-{player_id:02}")
                for player_id in range(1, 251)
            ],
        )

    monkeypatch.setattr(create_training_tables, "CH_LOADS_DB", ch_path)
    monkeypatch.setattr(create_training_tables, "SOURCE_RUNTIME_DB", runtime_path)
    with sqlite3.connect(":memory:") as connection:
        create_training_tables.create_load_table(connection)
        training_columns = [
            row[1]
            for row in connection.execute('PRAGMA table_info("load")')
            if row[1] not in {"timestamp_utc", "period"}
        ]

    assert training_columns == [str(i) for i in range(11, 82)]
