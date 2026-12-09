import sqlite3

import pytest

from src.ingestion.original_data import table_loading_original


def _connection_with_availability(at_home, at_station):
    connection = sqlite3.connect(":memory:")
    for ev_num in ("1", "2"):
        connection.execute(
            f'CREATE TABLE ev{ev_num}_at_home (period INTEGER, "1" INTEGER)'
        )
        connection.execute(
            f'CREATE TABLE ev{ev_num}_at_charging_station '
            '(period INTEGER, "1" INTEGER)'
        )
        connection.executemany(
            f'INSERT INTO ev{ev_num}_at_home VALUES (?, ?)',
            list(enumerate(at_home, start=1)),
        )
        connection.executemany(
            f'INSERT INTO ev{ev_num}_at_charging_station VALUES (?, ?)',
            list(enumerate(at_station, start=1)),
        )
    return connection


def test_original_ev_states_encode_home_away_and_station(monkeypatch):
    connection = _connection_with_availability(
        at_home=[1, 0, 0, 0],
        at_station=[0, 0, 1, 0],
    )
    monkeypatch.setattr(table_loading_original, "init_source_conn", connection)

    table_loading_original.add_combined_ev_states()

    for ev_num in ("1", "2"):
        states = [
            row[0]
            for row in connection.execute(
                f'SELECT "1" FROM ev{ev_num}_status ORDER BY period'
            )
        ]
        assert states == [0, 1, 3, 1]
    connection.close()


def test_original_ev_states_prefer_home_on_overlap(monkeypatch):
    connection = _connection_with_availability(
        at_home=[1, 0],
        at_station=[1, 0],
    )
    monkeypatch.setattr(table_loading_original, "init_source_conn", connection)

    table_loading_original.add_combined_ev_states()

    for ev_num in ("1", "2"):
        states = [
            row[0]
            for row in connection.execute(
                f'SELECT "1" FROM ev{ev_num}_status ORDER BY period'
            )
        ]
        assert states == [0, 1]
    connection.close()


def test_original_ev_states_reject_non_binary_availability(monkeypatch):
    connection = _connection_with_availability([0, 2], [0, 0])
    monkeypatch.setattr(table_loading_original, "init_source_conn", connection)

    with pytest.raises(ValueError):
        table_loading_original.add_combined_ev_states()
    connection.close()
