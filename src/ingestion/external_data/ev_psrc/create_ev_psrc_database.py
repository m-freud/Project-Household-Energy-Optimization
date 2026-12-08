from pathlib import Path
import math
import sqlite3

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[4]
TRIPS_CSV = ROOT_DIR / "data" / "dataset_PRSC_EV" / "gpstrips_filtered.csv"
STAGING_DIR = ROOT_DIR / "sqlite" / "staging"
DATABASE_PATH = STAGING_DIR / "PSRC_ev_status.db"

PERIODS_PER_DAY = 96
DAYS_PER_BATCH = 250

REQUIRED_COLUMNS = {
    "veh_id",
    "date",
    "trip_no",
    "start_time",
    "duration",
    "dist_km",
    "to_home",
    "to_work",
    "tour_h_h",
    "tour_h_w",
    "tour_w_h",
    "tour_w_w",
    "work_day",
}
DESTINATION_FLAGS = (
    "to_home",
    "to_work",
    "tour_h_h",
    "tour_h_w",
    "tour_w_h",
    "tour_w_w",
)


def _classify_destination(
    *,
    to_home: bool,
    to_work: bool,
    tour_w_h: bool,
    tour_h_h: bool,
    tour_h_w: bool,
    tour_w_w: bool,
    context: str,
) -> str:
    if to_home and to_work:
        raise ValueError(f"Both to_home and to_work are true for {context}")
    if to_home:
        return "home"
    if to_work:
        return "work"

    tour_home = tour_w_h or tour_h_h
    tour_work = tour_h_w or tour_w_w
    if tour_home and tour_work:
        raise ValueError(f"Tour destination flags disagree for {context}")
    if tour_home:
        return "home"
    if tour_work:
        return "work"
    return "other"


def _build_day_state(day_trips: pd.DataFrame) -> tuple[list[int], list[int]]:
    status = [0] * PERIODS_PER_DAY
    at_charging_station = [0] * PERIODS_PER_DAY
    trips = list(day_trips.sort_values("trip_no").itertuples(index=False))

    for index, trip in enumerate(trips):
        context = (
            f"veh_id={trip.veh_id!r}, date={trip.date}, trip_no={trip.trip_no}"
        )
        destination = _classify_destination(
            to_home=bool(trip.to_home),
            to_work=bool(trip.to_work),
            tour_w_h=bool(trip.tour_w_h),
            tour_h_h=bool(trip.tour_h_h),
            tour_h_w=bool(trip.tour_h_w),
            tour_w_w=bool(trip.tour_w_w),
            context=context,
        )

        start_period = int(round(trip.start_minutes / 15.0)) + 1  # type: ignore
        trip_start_idx = max(0, min(PERIODS_PER_DAY - 1, start_period - 1))
        trip_periods = max(1, int(round(float(trip.duration) / 15.0)))  # type: ignore
        trip_end_idx = min(PERIODS_PER_DAY, trip_start_idx + trip_periods)

        for period_idx in range(trip_start_idx, trip_end_idx):
            status[period_idx] = 1
            at_charging_station[period_idx] = 0

        if index + 1 < len(trips):
            next_start_period = int(round(trips[index + 1].start_minutes / 15.0)) + 1 # type: ignore
            next_start_idx = max(
                trip_end_idx,
                min(PERIODS_PER_DAY, next_start_period - 1),
            )
        else:
            next_start_idx = PERIODS_PER_DAY

        parked_status = (
            0 if destination == "home"
            else 3 if destination == "work"
            else 2
        )
        station_flag = int(destination == "work")
        for period_idx in range(trip_end_idx, next_start_idx):
            status[period_idx] = parked_status
            at_charging_station[period_idx] = station_flag

    return status, at_charging_station


def _load_trips() -> pd.DataFrame:
    trips = pd.read_csv(TRIPS_CSV)
    missing_columns = REQUIRED_COLUMNS - set(trips.columns)
    if missing_columns:
        raise ValueError(
            f"{TRIPS_CSV} is missing required columns: {sorted(missing_columns)}"
        )
    if trips.empty:
        raise ValueError(f"No PSRC trips found in {TRIPS_CSV}")

    key_columns = ["veh_id", "date", "trip_no"]
    if trips[key_columns].isna().any().any():
        raise ValueError("PSRC trips contain null vehicle, date, or trip number values")
    required_values = [
        "start_time",
        "duration",
        "dist_km",
        "work_day",
        *DESTINATION_FLAGS,
    ]
    if trips[required_values].isna().any().any():
        raise ValueError("PSRC trips contain null timing, distance, or destination values")
    if trips.duplicated(key_columns).any():
        raise ValueError("PSRC trips contain duplicate vehicle/date/trip number keys")

    for column in DESTINATION_FLAGS:
        if not trips[column].isin([True, False]).all():
            raise ValueError(f"PSRC trip flag {column} contains non-boolean values")
        trips[column] = trips[column].astype(bool)
    if not trips["work_day"].isin([True, False]).all():
        raise ValueError("PSRC work_day contains non-boolean values")
    trips["work_day"] = trips["work_day"].astype(bool)

    trips["trip_no"] = pd.to_numeric(trips["trip_no"], errors="raise")
    trips["duration"] = pd.to_numeric(trips["duration"], errors="raise")
    trips["dist_km"] = pd.to_numeric(trips["dist_km"], errors="raise")
    trips["veh_id"] = trips["veh_id"].astype(str)
    trips["date"] = trips["date"].astype(str)
    if trips.duplicated(key_columns).any():
        raise ValueError("PSRC trips contain duplicate vehicle/date/trip number keys")

    for column in ("trip_no", "duration", "dist_km"):
        if not trips[column].map(math.isfinite).all():
            raise ValueError(f"PSRC {column} values must be finite")
    if (trips["trip_no"] < 1).any() or (trips["trip_no"] % 1 != 0).any():
        raise ValueError("PSRC trip numbers must be positive integers")
    if (trips["duration"] < 0).any() or (trips["dist_km"] < 0).any():
        raise ValueError("PSRC trip durations and distances must be non-negative")

    start_times = pd.to_timedelta(trips["start_time"], errors="raise")
    trips["start_minutes"] = start_times.dt.total_seconds() / 60.0
    if ((trips["start_minutes"] < 0) | (trips["start_minutes"] >= 24 * 60)).any():
        raise ValueError("PSRC start times must fall within a single calendar day")

    inconsistent_work_days = (
        trips.groupby(["veh_id", "date"], sort=False)["work_day"].nunique().gt(1)
    )
    if inconsistent_work_days.any():
        raise ValueError("PSRC work_day values are inconsistent within a vehicle-day")

    return trips.sort_values(["veh_id", "date", "trip_no"]).reset_index(drop=True)


def _create_tables(connection: sqlite3.Connection) -> None:
    for table in (
        "ev_status",
        "ev_at_charging_station",
        "ev_distances",
        "ev_metadata",
    ):
        connection.execute(f'DROP TABLE IF EXISTS "{table}"')

    connection.execute("""
        CREATE TABLE ev_status (
            veh_id TEXT NOT NULL,
            date TEXT NOT NULL,
            period INTEGER NOT NULL CHECK (period BETWEEN 1 AND 96),
            status INTEGER NOT NULL CHECK (status IN (0, 1, 2, 3))
        )
    """)
    connection.execute("""
        CREATE TABLE ev_at_charging_station (
            veh_id TEXT NOT NULL,
            date TEXT NOT NULL,
            period INTEGER NOT NULL CHECK (period BETWEEN 1 AND 96),
            at_charging_station INTEGER NOT NULL CHECK (at_charging_station IN (0, 1))
        )
    """)
    connection.execute("""
        CREATE TABLE ev_distances (
            veh_id TEXT NOT NULL,
            date TEXT NOT NULL,
            trip_no INTEGER NOT NULL,
            dist_km REAL NOT NULL
        )
    """)
    connection.execute("""
        CREATE TABLE ev_metadata (
            veh_id TEXT NOT NULL,
            date TEXT NOT NULL,
            trip_count INTEGER NOT NULL,
            total_distance REAL NOT NULL,
            mean_trip_distance REAL NOT NULL,
            max_trip_distance REAL NOT NULL,
            first_departure INTEGER,
            last_arrival INTEGER,
            driving_periods INTEGER NOT NULL,
            away_periods INTEGER NOT NULL,
            home_periods INTEGER NOT NULL,
            away_fraction REAL NOT NULL,
            work_day INTEGER NOT NULL CHECK (work_day IN (0, 1)),
            timesteps_at_station INTEGER NOT NULL,
            PRIMARY KEY (veh_id, date)
        )
    """)


def _insert_batch(
    connection: sqlite3.Connection,
    status_rows: list[tuple],
    station_rows: list[tuple],
    distance_rows: list[tuple],
    metadata_rows: list[tuple],
) -> None:
    connection.executemany(
        "INSERT INTO ev_status (veh_id, date, period, status) VALUES (?, ?, ?, ?)",
        status_rows,
    )
    connection.executemany(
        """
        INSERT INTO ev_at_charging_station
            (veh_id, date, period, at_charging_station)
        VALUES (?, ?, ?, ?)
        """,
        station_rows,
    )
    connection.executemany(
        "INSERT INTO ev_distances (veh_id, date, trip_no, dist_km) VALUES (?, ?, ?, ?)",
        distance_rows,
    )
    connection.executemany(
        """
        INSERT INTO ev_metadata (
            veh_id, date, trip_count, total_distance, mean_trip_distance,
            max_trip_distance, first_departure, last_arrival, driving_periods,
            away_periods, home_periods, away_fraction, work_day,
            timesteps_at_station
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        metadata_rows,
    )


def _create_indexes(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE UNIQUE INDEX idx_ev_status_vehicle_day_period
        ON ev_status (veh_id, date, period)
    """)
    connection.execute("""
        CREATE UNIQUE INDEX idx_ev_station_vehicle_day_period
        ON ev_at_charging_station (veh_id, date, period)
    """)
    connection.execute("""
        CREATE UNIQUE INDEX idx_ev_distances_vehicle_day_trip
        ON ev_distances (veh_id, date, trip_no)
    """)
    connection.execute("""
        CREATE INDEX idx_ev_metadata_total_distance
        ON ev_metadata (total_distance)
    """)


def build_database(trips: pd.DataFrame, database_path: Path = DATABASE_PATH) -> None:
    grouped = trips.groupby(["veh_id", "date"], sort=False)
    expected_days = grouped.ngroups
    expected_station_days = int(grouped["work_day"].first().sum())
    expected_status_rows = expected_days * PERIODS_PER_DAY
    expected_station_rows = expected_station_days * PERIODS_PER_DAY
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    status_rows: list[tuple] = []
    station_rows: list[tuple] = []
    distance_rows: list[tuple] = []
    metadata_rows: list[tuple] = []

    with sqlite3.connect(database_path) as connection:
        _create_tables(connection)

        for day_index, ((veh_id, date), day_trips) in enumerate(grouped, start=1):
            status, station = _build_day_state(day_trips)
            work_day = bool(day_trips["work_day"].iloc[0])
            if not work_day and any(station):
                raise ValueError(
                    f"Work destination found on non-work day for "
                    f"veh_id={veh_id!r}, date={date}"
                )
            status_rows.extend(
                (veh_id, date, period, value)
                for period, value in enumerate(status, start=1)
            )
            if work_day:
                station_rows.extend(
                    (veh_id, date, period, value)
                    for period, value in enumerate(station, start=1)
                )
            distance_rows.extend(
                (
                    veh_id,
                    date,
                    int(trip.trip_no), # type: ignore
                    float(trip.dist_km), # type: ignore
                )
                for trip in day_trips.itertuples(index=False)
            )

            driving_periods = [i + 1 for i, value in enumerate(status) if value == 1]
            total_distance = float(day_trips["dist_km"].sum())
            metadata_rows.append(
                (
                    veh_id,
                    date,
                    len(day_trips),
                    total_distance,
                    float(day_trips["dist_km"].mean()),
                    float(day_trips["dist_km"].max()),
                    driving_periods[0] if driving_periods else None,
                    driving_periods[-1] if driving_periods else None,
                    len(driving_periods),
                    sum(value != 0 for value in status),
                    sum(value == 0 for value in status),
                    sum(value != 0 for value in status) / PERIODS_PER_DAY,
                    int(work_day),
                    sum(station),
                )
            )

            if day_index % DAYS_PER_BATCH == 0:
                _insert_batch(
                    connection,
                    status_rows,
                    station_rows,
                    distance_rows,
                    metadata_rows,
                )
                status_rows.clear()
                station_rows.clear()
                distance_rows.clear()
                metadata_rows.clear()
                if day_index % 5000 == 0:
                    print(f"Processed {day_index}/{expected_days} vehicle-days")

        _insert_batch(
            connection,
            status_rows,
            station_rows,
            distance_rows,
            metadata_rows,
        )
        _create_indexes(connection)

        actual_status_rows = connection.execute(
            "SELECT COUNT(*) FROM ev_status"
        ).fetchone()[0]
        actual_station_rows = connection.execute(
            "SELECT COUNT(*) FROM ev_at_charging_station"
        ).fetchone()[0]
        actual_metadata_rows = connection.execute(
            "SELECT COUNT(*) FROM ev_metadata"
        ).fetchone()[0]
        actual_distance_rows = connection.execute(
            "SELECT COUNT(*) FROM ev_distances"
        ).fetchone()[0]
        actual_station_days = connection.execute("""
            SELECT COUNT(*)
            FROM (SELECT veh_id, date FROM ev_at_charging_station GROUP BY veh_id, date)
        """).fetchone()[0]
        missing_workday_station_days = connection.execute("""
            SELECT COUNT(*)
            FROM ev_metadata AS metadata
            WHERE metadata.work_day = 1
              AND NOT EXISTS (
                  SELECT 1
                  FROM ev_at_charging_station AS station
                  WHERE station.veh_id = metadata.veh_id
                    AND station.date = metadata.date
              )
        """).fetchone()[0]
        non_workday_station_days = connection.execute("""
            SELECT COUNT(*)
            FROM ev_at_charging_station AS station
            JOIN ev_metadata AS metadata
              USING (veh_id, date)
            WHERE metadata.work_day = 0
        """).fetchone()[0]
        invalid_station_rows = connection.execute("""
            SELECT COUNT(*)
            FROM ev_at_charging_station AS station
            JOIN ev_status AS status
              USING (veh_id, date, period)
            WHERE station.at_charging_station !=
                CASE WHEN status.status = 3 THEN 1 ELSE 0 END
        """).fetchone()[0]
        if (
            actual_status_rows != expected_status_rows
            or actual_station_rows != expected_station_rows
            or actual_station_days != expected_station_days
            or actual_metadata_rows != expected_days
            or actual_distance_rows != len(trips)
            or missing_workday_station_days
            or non_workday_station_days
            or invalid_station_rows
        ):
            raise RuntimeError(
                "PSRC staging table row counts or charging-state invariants are invalid"
            )

    print(
        f"Processed {len(trips)} trips across {expected_days} vehicle-days "
        f"({expected_station_days} work-days)"
    )
    print(f"Wrote status and charging availability to {database_path}")


def main() -> None:
    trips = _load_trips()
    build_database(trips)


if __name__ == "__main__":
    main()
