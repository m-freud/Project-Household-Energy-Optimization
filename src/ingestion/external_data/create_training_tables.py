import sqlite3
from pathlib import Path
import random

ROOT_DIR = Path(__file__).resolve().parents[3]
STAGING_DIR = ROOT_DIR / "sqlite" / "staging"
CH_LOADS_DB = STAGING_DIR / "CH_loads.db"
DE_PV_DB = STAGING_DIR / "DE_pv_gen.db"
PSRC_DB = STAGING_DIR / "PSRC_ev_status.db"
SOURCE_RUNTIME_DB = ROOT_DIR / "sqlite" / "source_runtime.db"
TRAINING_DB = ROOT_DIR / "sqlite" / "source_runtime_training.db"

PSRC_TRAINING_PROFILE_LIMIT = 1_000
PSRC_TRAINING_SEED = 42
PV_EXCLUDED_PLAYER = "residential3"
PV_BEFORE_YEAR = 2018
PV_FACTOR = 0.8
PERIOD_HOURS = 0.25


def create_load_table(conn: sqlite3.Connection) -> None:
    """Create load training data without the households used by runtime."""
    conn.execute("ATTACH DATABASE ? AS ch", (str(CH_LOADS_DB),))
    conn.execute("ATTACH DATABASE ? AS runtime", (str(SOURCE_RUNTIME_DB),))
    try:
        columns = [r[1] for r in conn.execute("PRAGMA ch.table_info(load)")][2:]
        used = {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT source_household_id "
                "FROM runtime.runtime_load_profiles"
            )
        }
        if not used:
            raise RuntimeError("Runtime load source mapping contains no households")
        training = [c for c in columns if c not in used]
        select_cols = ", ".join(f'"{c}"' for c in ["timestamp_utc", "period", *training])

        conn.execute('DROP TABLE IF EXISTS main."load"')
        conn.execute(f'CREATE TABLE main."load" AS SELECT {select_cols} FROM ch."load" ORDER BY timestamp_utc')
        conn.commit()
        print(f"load: {len(training)} households")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("DETACH DATABASE runtime")
        conn.execute("DETACH DATABASE ch")


def create_pv_gen_table(conn: sqlite3.Connection) -> None:
    """Create pool-filtered PV profiles before PV_BEFORE_YEAR, scaled by PV_FACTOR."""
    conn.execute("ATTACH DATABASE ? AS de", (str(DE_PV_DB),))
    try:
        columns = [
            row[1]
            for row in conn.execute('PRAGMA de.table_info("pv_gen")').fetchall()
            if row[1] not in {"timestamp_utc", "period"}
        ]
        training = [column for column in columns if column != PV_EXCLUDED_PLAYER]
        if not training:
            raise ValueError("No PV training profiles remain after excluding runtime profiles")

        pool_columns = {
            row[1]
            for row in conn.execute('PRAGMA de.table_info("pv_gen_pool")').fetchall()
        }
        missing_pool_columns = {"household_id", "date"} - pool_columns
        if missing_pool_columns:
            raise ValueError(
                f"pv_gen_pool is missing required columns: {sorted(missing_pool_columns)}"
            )

        conn.execute('DROP TABLE IF EXISTS main."pv_gen_replacement"')
        cutoff_date = f"{PV_BEFORE_YEAR}-01-01"
        player_placeholders = ", ".join("?" for _ in training)
        pool_rows = conn.execute(
            f"""
            SELECT household_id, date, shift_periods
            FROM de.pv_gen_pool
            WHERE household_id IN ({player_placeholders})
              AND date < ?
            """,
            [*training, cutoff_date],
        ).fetchall()
        shifts_by_date: dict[str, dict[str, int]] = {}
        for household_id, date, shift_periods in pool_rows:
            shifts_by_date.setdefault(str(date), {})[str(household_id)] = int(
                shift_periods
            )

        selected_columns = ", ".join(f'"{column}"' for column in training)
        source_rows = conn.execute(
            f"""
            SELECT timestamp_utc, period, {selected_columns}
            FROM de.pv_gen
            WHERE timestamp_utc < ?
            ORDER BY timestamp_utc
            """,
            (cutoff_date,),
        ).fetchall()
        source_days: dict[str, dict[int, tuple]] = {}
        for timestamp, period, *values in source_rows:
            profile_date = str(timestamp)[:10]
            if profile_date in shifts_by_date:
                source_days.setdefault(profile_date, {})[int(period)] = tuple(values)

        replacement_rows = []
        for timestamp, period, *values in source_rows:
            profile_date = str(timestamp)[:10]
            shifts = shifts_by_date.get(profile_date)
            if shifts is None:
                continue
            day_values = source_days[profile_date]
            period = int(period)
            profile_values = []
            for index, column in enumerate(training):
                shift = shifts.get(column)
                if shift is None:
                    profile_values.append(None)
                    continue
                source_period = period - shift
                source_value = (
                    day_values.get(source_period, (None,) * len(training))[index]
                    if 1 <= source_period <= 96
                    else None
                )
                profile_values.append(
                    (float(source_value) if source_value is not None else 0.0)
                    * PV_FACTOR
                )
            replacement_rows.append((timestamp, period, *profile_values))

        column_definitions = ", ".join(
            f'"{column}" REAL' for column in training
        )
        conn.execute(
            'CREATE TABLE main."pv_gen_replacement" '
            f'("timestamp_utc" TEXT, "period" INTEGER, {column_definitions})'
        )
        insert_columns = ", ".join(
            f'"{column}"' for column in ("timestamp_utc", "period", *training)
        )
        placeholders = ", ".join("?" for _ in range(len(training) + 2))
        conn.executemany(
            f'INSERT INTO main."pv_gen_replacement" ({insert_columns}) '
            f'VALUES ({placeholders})',
            replacement_rows,
        )
        row_count = len(replacement_rows)
        conn.execute('DROP TABLE IF EXISTS main."pv_gen"')
        conn.execute(
            'ALTER TABLE main."pv_gen_replacement" RENAME TO "pv_gen"'
        )
        print(f"pv_gen: {len(training)} profiles, {row_count} rows from pv_gen_pool")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("DETACH DATABASE de")


def create_psrc_ev_status_tables(conn: sqlite3.Connection) -> None:
    """Create capped PSRC training profiles after excluding runtime vehicles."""
    conn.execute("ATTACH DATABASE ? AS psrc", (str(PSRC_DB),))
    conn.execute("ATTACH DATABASE ? AS runtime", (str(SOURCE_RUNTIME_DB),))
    try:
        runtime_vehicles = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT veh_id FROM runtime.psrc_runtime_profiles"
            )
        }
        vehicle_days: dict[str, list[str]] = {}
        for veh_id, date in conn.execute(
            "SELECT veh_id, date FROM psrc.ev_metadata ORDER BY veh_id, date"
        ):
            if veh_id not in runtime_vehicles:
                vehicle_days.setdefault(str(veh_id), []).append(str(date))

        if not vehicle_days:
            raise RuntimeError("No non-runtime PSRC vehicle-days available for training")
        if len(vehicle_days) > PSRC_TRAINING_PROFILE_LIMIT:
            raise RuntimeError(
                f"PSRC has {len(vehicle_days)} non-runtime vehicles, more than the "
                f"{PSRC_TRAINING_PROFILE_LIMIT}-profile training cap"
            )

        rng = random.Random(PSRC_TRAINING_SEED)
        selected_days = [
            (veh_id, rng.choice(dates))
            for veh_id, dates in sorted(vehicle_days.items())
        ]
        selected_set = set(selected_days)
        remaining_days = [
            (veh_id, date)
            for veh_id, dates in vehicle_days.items()
            for date in dates
            if (veh_id, date) not in selected_set
        ]
        additional_count = min(
            PSRC_TRAINING_PROFILE_LIMIT - len(selected_days),
            len(remaining_days),
        )
        selected_days.extend(rng.sample(remaining_days, additional_count))
        selected_days.sort()

        profile_statuses: dict[str, list[int]] = {}
        profile_stations: dict[str, list[int]] = {}
        profile_metadata: list[tuple[str, str, str, int, float]] = []
        for profile_number, (veh_id, date) in enumerate(selected_days, start=1):
            profile_id = str(profile_number)
            rows = conn.execute(
                """
                SELECT period, status
                FROM psrc.ev_status
                WHERE veh_id = ? AND date = ?
                ORDER BY period
                """,
                (veh_id, date),
            ).fetchall()
            if [row[0] for row in rows] != list(range(1, 97)):
                raise ValueError(
                    f"PSRC {veh_id} {date}: expected 96 status periods for training"
                )
            statuses = [int(row[1]) for row in rows]
            if any(value not in (0, 1, 2, 3) for value in statuses):
                raise ValueError(
                    f"PSRC {veh_id} {date}: invalid status value for training"
                )
            profile_statuses[profile_id] = statuses
            metadata = conn.execute(
                """
                SELECT work_day, timesteps_at_station
                FROM psrc.ev_metadata
                WHERE veh_id = ? AND date = ?
                """,
                (veh_id, date),
            ).fetchone()
            if metadata is None:
                raise ValueError(f"PSRC metadata missing for {veh_id} {date}")
            work_day, timesteps_at_station = int(metadata[0]), int(metadata[1])
            if work_day not in (0, 1):
                raise ValueError(f"PSRC {veh_id} {date}: invalid work_day flag")

            station_rows = conn.execute(
                """
                SELECT period, at_charging_station
                FROM psrc.ev_at_charging_station
                WHERE veh_id = ? AND date = ?
                ORDER BY period
                """,
                (veh_id, date),
            ).fetchall()
            if work_day:
                if [row[0] for row in station_rows] != list(range(1, 97)):
                    raise ValueError(
                        f"PSRC work-day {veh_id} {date}: expected 96 charging-station periods"
                    )
                station = [int(row[1]) for row in station_rows]
            else:
                if station_rows:
                    raise ValueError(
                        f"PSRC non-work-day {veh_id} {date} has charging-station rows"
                    )
                station = [0] * 96
            if any(value not in (0, 1) for value in station):
                raise ValueError(f"PSRC {veh_id} {date}: invalid charging-station flag")
            if any(
                bool(flag) != (status == 3)
                for flag, status in zip(station, profile_statuses[profile_id])
            ):
                raise ValueError(
                    f"PSRC {veh_id} {date}: status 3 must match charging-station flags"
                )
            if sum(station) != timesteps_at_station:
                raise ValueError(
                    f"PSRC {veh_id} {date}: station flags do not match metadata duration"
                )
            profile_stations[profile_id] = station
            profile_metadata.append(
                (
                    profile_id,
                    veh_id,
                    date,
                    work_day,
                    timesteps_at_station * PERIOD_HOURS,
                )
            )

        profile_columns = [str(i) for i in range(1, len(selected_days) + 1)]
        for table_name, profiles in (
            ("ev1_status", profile_statuses),
            ("ev2_status", profile_statuses),
            ("ev_at_charging_station", profile_stations),
        ):
            conn.execute(f'DROP TABLE IF EXISTS main."{table_name}"')
            column_definitions = ", ".join(
                f'"{profile_id}" INTEGER' for profile_id in profile_columns
            )
            conn.execute(
                f'CREATE TABLE main."{table_name}" '
                f'("period" INTEGER PRIMARY KEY, {column_definitions})'
            )
            conn.executemany(
                f'INSERT INTO main."{table_name}" ("period") VALUES (?)',
                [(period,) for period in range(1, 97)],
            )
            profile_chunk_size = 250
            for start in range(0, len(profile_columns), profile_chunk_size):
                profile_chunk = profile_columns[start : start + profile_chunk_size]
                assignments = ", ".join(
                    f'"{profile_id}" = ?' for profile_id in profile_chunk
                )
                conn.executemany(
                    f'UPDATE main."{table_name}" SET {assignments} '
                    'WHERE "period" = ?',
                    [
                        (
                            *(profiles[profile_id][period - 1] for profile_id in profile_chunk),
                            period,
                        )
                        for period in range(1, 97)
                    ],
                )

        conn.execute("DROP TABLE IF EXISTS main.ev_metadata")
        conn.execute("""
            CREATE TABLE main.ev_metadata (
                profile_id TEXT PRIMARY KEY,
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                work_day INTEGER NOT NULL CHECK (work_day IN (0, 1)),
                time_at_station REAL NOT NULL,
                UNIQUE (veh_id, date)
            )
        """)
        conn.executemany(
            """
            INSERT INTO main.ev_metadata
                (profile_id, veh_id, date, work_day, time_at_station)
            VALUES (?, ?, ?, ?, ?)
            """,
            profile_metadata,
        )
        conn.commit()
        print(
            f"PSRC EV training: {len(profile_metadata)} vehicle-days from "
            f"{len(vehicle_days)} non-runtime vehicles per channel"
        )
    finally:
        conn.execute("DETACH DATABASE psrc")
        conn.execute("DETACH DATABASE runtime")


def main():
    TRAINING_DB.unlink(missing_ok=True)
    conn = sqlite3.connect(TRAINING_DB)
    try:
        create_load_table(conn)
        create_pv_gen_table(conn)
        create_psrc_ev_status_tables(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
