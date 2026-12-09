import sqlite3

import pandas as pd
import pytest

from src.ingestion.external_data.ev_psrc.create_ev_psrc_database import (
    _build_day_state,
    _classify_destination,
    build_database,
)


def _classify(**overrides):
    flags = {
        "to_home": False,
        "to_work": False,
        "tour_w_h": False,
        "tour_h_h": False,
        "tour_h_w": False,
        "tour_w_w": False,
        "context": "test trip",
    }
    flags.update(overrides)
    return _classify_destination(**flags)


def test_primary_destination_flags_override_tour_flags():
    assert _classify(
        to_work=True,
        tour_w_h=True,
        tour_h_w=True,
    ) == "work"


@pytest.mark.parametrize(
    "tour_flag",
    ["tour_h_h", "tour_w_h", "tour_h_w", "tour_w_w"],
)
def test_intermediate_tour_stops_classify_as_other(tour_flag):
    assert _classify(**{tour_flag: True}) == "other"


@pytest.mark.parametrize(
    "flags",
    [
        {"to_home": True, "to_work": True},
        {"tour_w_h": True, "tour_h_w": True},
    ],
)
def test_conflicting_destination_flags_raise(flags):
    with pytest.raises(ValueError, match="destination|to_home"):
        _classify(**flags)


def test_day_state_marks_work_stop_until_next_departure():
    trips = pd.DataFrame(
        [
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 56,
                "duration": 30,
                "to_home": False,
                "to_work": True,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": True,
                "tour_w_w": False,
            },
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 2,
                "start_minutes": 180,
                "duration": 15,
                "to_home": True,
                "to_work": False,
                "tour_w_h": True,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            },
        ]
    )

    status, at_station = _build_day_state(trips)

    assert len(status) == 96
    assert status[:4] == [0] * 4
    assert status[4:6] == [1, 1]
    assert status[6:12] == [3] * 6
    assert at_station[6:12] == [1] * 6
    assert status[12] == 1
    assert status[13:] == [0] * 83
    assert not any(at_station[:6])
    assert not any(at_station[12:])


def test_day_state_marks_non_work_stop_as_idle():
    trips = pd.DataFrame(
        [
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 60,
                "duration": 15,
                "dist_km": 5.0,
                "to_home": False,
                "to_work": False,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            },
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 2,
                "start_minutes": 180,
                "duration": 15,
                "dist_km": 5.0,
                "to_home": True,
                "to_work": False,
                "tour_w_h": True,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            },
        ]
    )

    status, at_station = _build_day_state(trips)

    assert status[5:12] == [2] * 7
    assert at_station[5:12] == [0] * 7


def test_day_state_clips_a_drive_at_day_end():
    trips = pd.DataFrame(
        [
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 1425,
                "duration": 60,
                "to_home": False,
                "to_work": True,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            }
        ]
    )

    status, at_station = _build_day_state(trips)

    assert status[-1] == 1
    assert sum(value == 1 for value in status) == 1
    assert sum(at_station) == 0


def test_station_flag_stops_when_rounded_final_slot_is_driving():
    trips = pd.DataFrame(
        [
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 60,
                "duration": 15,
                "to_home": False,
                "to_work": True,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            },
            {
                "veh_id": "v1",
                "date": "2020-01-01",
                "trip_no": 2,
                "start_minutes": 1436,
                "duration": 15,
                "to_home": True,
                "to_work": False,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
            },
        ]
    )

    status, at_station = _build_day_state(trips)

    assert status[-1] == 1
    assert at_station[-1] == 0
    assert at_station[5:-1] == [1] * 90


def test_station_table_only_contains_work_days(tmp_path):
    trips = pd.DataFrame(
        [
            {
                "veh_id": "work_vehicle",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 360,
                "duration": 15,
                "dist_km": 10.0,
                "to_home": False,
                "to_work": True,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
                "work_day": True,
            },
            {
                "veh_id": "home_vehicle",
                "date": "2020-01-01",
                "trip_no": 1,
                "start_minutes": 360,
                "duration": 15,
                "dist_km": 5.0,
                "to_home": True,
                "to_work": False,
                "tour_w_h": False,
                "tour_h_h": False,
                "tour_h_w": False,
                "tour_w_w": False,
                "work_day": False,
            },
        ]
    )
    database_path = tmp_path / "psrc.db"

    build_database(trips, database_path)

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM ev_status").fetchone()[0] == 192
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM ev_at_charging_station"
            ).fetchone()[0]
            == 96
        )
        assert connection.execute("SELECT COUNT(*) FROM ev_metadata").fetchone()[0] == 2
        station_days = connection.execute(
            "SELECT veh_id, date FROM ev_at_charging_station "
            "GROUP BY veh_id, date"
        ).fetchall()
        assert station_days == [("work_vehicle", "2020-01-01")]
        metadata_station_steps = connection.execute(
            "SELECT timesteps_at_station FROM ev_metadata "
            "WHERE veh_id = 'home_vehicle'"
        ).fetchone()[0]
        assert metadata_station_steps == 0
