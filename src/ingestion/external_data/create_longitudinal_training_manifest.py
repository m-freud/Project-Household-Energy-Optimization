from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[3]
SQLITE_DIR = ROOT_DIR / "sqlite"
STAGING_DIR = SQLITE_DIR / "staging"
CH_LOADS_DB = STAGING_DIR / "CH_loads.db"
PSRC_DB = STAGING_DIR / "PSRC_ev_status.db"
SOURCE_RUNTIME_DB = SQLITE_DIR / "source_runtime.db"
TRAINING_DB = SQLITE_DIR / "source_runtime_training.db"

MANIFEST_TABLE = "longitudinal_profile_manifest"
PERIODS_PER_DAY = 96
RUNTIME_DAYS_PER_ENTITY = 25
RUNTIME_HOUSEHOLDS_PER_CHANNEL = 250

ManifestRow = tuple[
    str,
    str,
    str,
    str,
    str,
    int | None,
    int | None,
    int | None,
]


def _require_tables(
    connection: sqlite3.Connection,
    schema: str,
    required_tables: set[str],
) -> None:
    present = {
        row[0]
        for row in connection.execute(
            f"SELECT name FROM {schema}.sqlite_master WHERE type = 'table'"
        )
    }
    missing = required_tables - present
    if missing:
        raise RuntimeError(
            f"{schema} database is missing tables: {', '.join(sorted(missing))}"
        )


def _read_runtime_load_profiles(
    connection: sqlite3.Connection,
) -> list[tuple[int, str, str]]:
    profiles = [
        (int(household_id), str(source_id), str(profile_date))
        for household_id, source_id, profile_date in connection.execute(
            """
            SELECT household_id, source_household_id, date
            FROM runtime.runtime_load_profiles
            ORDER BY household_id
            """
        )
    ]
    household_ids = {row[0] for row in profiles}
    if household_ids != set(range(1, RUNTIME_HOUSEHOLDS_PER_CHANNEL + 1)):
        raise ValueError(
            "Load runtime mapping must contain household IDs "
            f"1..{RUNTIME_HOUSEHOLDS_PER_CHANNEL}"
        )
    counts_by_source = Counter(source_id for _, source_id, _ in profiles)
    if len(counts_by_source) != (
        RUNTIME_HOUSEHOLDS_PER_CHANNEL // RUNTIME_DAYS_PER_ENTITY
    ):
        raise ValueError(
            "Load runtime mapping must use exactly "
            f"{RUNTIME_HOUSEHOLDS_PER_CHANNEL // RUNTIME_DAYS_PER_ENTITY} "
            "CH source households"
        )
    invalid_counts = {
        source_id: count
        for source_id, count in counts_by_source.items()
        if count != RUNTIME_DAYS_PER_ENTITY
    }
    if invalid_counts:
        raise ValueError(
            "Each CH source household must map to exactly "
            f"{RUNTIME_DAYS_PER_ENTITY} runtime households: {invalid_counts}"
        )
    if len({(source_id, profile_date) for _, source_id, profile_date in profiles}) != len(profiles):
        raise ValueError("Load runtime mapping contains duplicate source profile-days")
    return profiles


def _read_complete_load_training_dates(
    connection: sqlite3.Connection,
    source_id: str,
    cutoff_date: str,
) -> list[str]:
    if not source_id.isdigit():
        raise ValueError(f"Invalid CH source household ID: {source_id!r}")

    metadata_dates = {
        str(row[0])
        for row in connection.execute(
            """
            SELECT date
            FROM ch.base_load_metadata
            WHERE household_id = ? AND date < ?
            """,
            (source_id, cutoff_date),
        )
    }
    complete_dates = {
        str(row[0])
        for row in connection.execute(
            f"""
            SELECT substr(timestamp_utc, 1, 10)
            FROM ch.load
            WHERE substr(timestamp_utc, 1, 10) < ?
            GROUP BY substr(timestamp_utc, 1, 10)
            HAVING COUNT(*) = ?
               AND COUNT(DISTINCT period) = ?
               AND COUNT("{source_id}") = ?
            """,
            (cutoff_date, PERIODS_PER_DAY, PERIODS_PER_DAY, PERIODS_PER_DAY),
        )
    }

    stale_metadata = metadata_dates - complete_dates
    if stale_metadata:
        raise ValueError(
            f"CH {source_id} metadata includes incomplete days: "
            f"{sorted(stale_metadata)[:5]}"
        )
    return sorted(metadata_dates)


def _build_load_rows(
    connection: sqlite3.Connection,
) -> list[ManifestRow]:
    runtime_profiles = _read_runtime_load_profiles(connection)
    runtime_by_source: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for household_id, source_id, profile_date in runtime_profiles:
        runtime_by_source[source_id].append((household_id, profile_date))

    rows: list[ManifestRow] = []
    for source_id, profiles in sorted(runtime_by_source.items()):
        cutoff_date = min(profile_date for _, profile_date in profiles)
        training_dates = _read_complete_load_training_dates(
            connection,
            source_id,
            cutoff_date,
        )
        if not training_dates:
            raise ValueError(
                f"CH {source_id} has no complete training days before {cutoff_date}"
            )
        rows.extend(
            (
                "load",
                source_id,
                profile_date,
                "train",
                cutoff_date,
                None,
                None,
                None,
            )
            for profile_date in training_dates
        )
        rows.extend(
            (
                "load",
                source_id,
                profile_date,
                "runtime",
                cutoff_date,
                household_id,
                None,
                None,
            )
            for household_id, profile_date in profiles
        )
    return rows


def _read_runtime_ev_profiles(
    connection: sqlite3.Connection,
) -> list[tuple[int, int, str, str, int]]:
    profiles = [
        (int(ev_num), int(household_id), str(veh_id), str(profile_date), int(work_day))
        for ev_num, household_id, veh_id, profile_date, work_day in connection.execute(
            """
            SELECT ev_num, household_id, veh_id, date, work_day
            FROM runtime.psrc_runtime_profiles
            ORDER BY ev_num, household_id
            """
        )
    ]
    for ev_num in (1, 2):
        channel_profiles = [row for row in profiles if row[0] == ev_num]
        household_ids = {row[1] for row in channel_profiles}
        if household_ids != set(range(1, RUNTIME_HOUSEHOLDS_PER_CHANNEL + 1)):
            raise ValueError(
                f"EV{ev_num} runtime mapping must contain household IDs "
                f"1..{RUNTIME_HOUSEHOLDS_PER_CHANNEL}"
            )
        counts_by_vehicle = Counter(row[2] for row in channel_profiles)
        expected_vehicles = (
            RUNTIME_HOUSEHOLDS_PER_CHANNEL // RUNTIME_DAYS_PER_ENTITY
        )
        if len(counts_by_vehicle) != expected_vehicles:
            raise ValueError(
                f"EV{ev_num} runtime mapping must use exactly "
                f"{expected_vehicles} PSRC vehicles"
            )
        invalid_counts = {
            veh_id: count
            for veh_id, count in counts_by_vehicle.items()
            if count != RUNTIME_DAYS_PER_ENTITY
        }
        if invalid_counts:
            raise ValueError(
                f"Each EV{ev_num} vehicle must map to exactly "
                f"{RUNTIME_DAYS_PER_ENTITY} runtime households: {invalid_counts}"
            )
        profile_days = [(row[2], row[3]) for row in channel_profiles]
        if len(set(profile_days)) != len(profile_days):
            raise ValueError(f"EV{ev_num} runtime mapping has duplicate vehicle-days")

    vehicle_ids_by_channel = {
        ev_num: {row[2] for row in profiles if row[0] == ev_num}
        for ev_num in (1, 2)
    }
    if vehicle_ids_by_channel[1] & vehicle_ids_by_channel[2]:
        raise ValueError("A PSRC vehicle is assigned to both runtime EV channels")
    return profiles


def _build_ev_rows(connection: sqlite3.Connection) -> list[ManifestRow]:
    runtime_profiles = _read_runtime_ev_profiles(connection)
    runtime_by_vehicle: dict[str, list[tuple[int, int, str, int]]] = defaultdict(list)
    for ev_num, household_id, veh_id, profile_date, work_day in runtime_profiles:
        runtime_by_vehicle[veh_id].append(
            (ev_num, household_id, profile_date, work_day)
        )

    status_counts = {
        (str(veh_id), str(profile_date)): (int(row_count), int(period_count))
        for veh_id, profile_date, row_count, period_count in connection.execute(
            """
            SELECT veh_id, date, COUNT(*), COUNT(DISTINCT period)
            FROM psrc.ev_status
            GROUP BY veh_id, date
            """
        )
    }
    station_counts = {
        (str(veh_id), str(profile_date)): (int(row_count), int(period_count))
        for veh_id, profile_date, row_count, period_count in connection.execute(
            """
            SELECT veh_id, date, COUNT(*), COUNT(DISTINCT period)
            FROM psrc.ev_at_charging_station
            GROUP BY veh_id, date
            """
        )
    }
    metadata_by_vehicle: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for veh_id, profile_date, work_day in connection.execute(
        "SELECT veh_id, date, work_day FROM psrc.ev_metadata ORDER BY veh_id, date"
    ):
        metadata_by_vehicle[str(veh_id)].append(
            (str(profile_date), int(work_day))
        )

    rows: list[ManifestRow] = []
    for veh_id, profiles in sorted(runtime_by_vehicle.items()):
        cutoff_date = min(profile_date for _, _, profile_date, _ in profiles)
        ev_num = profiles[0][0]
        for profile_date, work_day in metadata_by_vehicle.get(veh_id, []):
            if profile_date >= cutoff_date:
                continue
            key = (veh_id, profile_date)
            if status_counts.get(key) != (PERIODS_PER_DAY, PERIODS_PER_DAY):
                raise ValueError(
                    f"PSRC {veh_id} {profile_date}: expected "
                    f"{PERIODS_PER_DAY} complete status periods"
                )
            expected_station_counts = (
                (PERIODS_PER_DAY, PERIODS_PER_DAY) if work_day else (0, 0)
            )
            if station_counts.get(key, (0, 0)) != expected_station_counts:
                raise ValueError(
                    f"PSRC {veh_id} {profile_date}: charging-station periods "
                    f"do not match work_day={work_day}"
                )
            rows.append(
                (
                    "ev_status",
                    veh_id,
                    profile_date,
                    "train",
                    cutoff_date,
                    None,
                    ev_num,
                    work_day,
                )
            )

        if not any(
            row[0] == "ev_status"
            and row[1] == veh_id
            and row[3] == "train"
            for row in rows
        ):
            raise ValueError(
                f"PSRC {veh_id} has no complete training days before {cutoff_date}"
            )

        rows.extend(
            (
                "ev_status",
                veh_id,
                profile_date,
                "runtime",
                cutoff_date,
                household_id,
                channel,
                work_day,
            )
            for channel, household_id, profile_date, work_day in profiles
        )

    return rows


def _write_manifest(
    connection: sqlite3.Connection,
    rows: list[ManifestRow],
) -> None:
    keys = [(row[0], row[1], row[2]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest contains duplicate target/entity/profile-date rows")
    for target, entity_id, profile_date, split, cutoff_date, _, ev_num, _ in rows:
        if split == "train" and profile_date >= cutoff_date:
            raise ValueError(
                f"Training profile {target}/{entity_id}/{profile_date} is not "
                f"before its runtime cutoff {cutoff_date}"
            )
        if split == "runtime" and profile_date < cutoff_date:
            raise ValueError(
                f"Runtime profile {target}/{entity_id}/{profile_date} precedes "
                f"its cutoff {cutoff_date}"
            )
        if target == "load" and ev_num is not None:
            raise ValueError("Load manifest rows cannot have an EV channel")
        if target == "ev_status" and ev_num not in (1, 2):
            raise ValueError("EV manifest rows must identify runtime channel 1 or 2")

    connection.execute(f'DROP TABLE IF EXISTS main."{MANIFEST_TABLE}"')
    connection.execute(f"""
        CREATE TABLE main."{MANIFEST_TABLE}" (
            target TEXT NOT NULL CHECK (target IN ('load', 'ev_status')),
            entity_id TEXT NOT NULL,
            profile_date TEXT NOT NULL,
            split TEXT NOT NULL CHECK (split IN ('train', 'runtime')),
            cutoff_date TEXT NOT NULL,
            runtime_household_id INTEGER,
            ev_num INTEGER CHECK (ev_num IN (1, 2)),
            work_day INTEGER CHECK (work_day IN (0, 1)),
            PRIMARY KEY (target, entity_id, profile_date),
            CHECK (
                (split = 'train' AND runtime_household_id IS NULL)
                OR
                (split = 'runtime' AND runtime_household_id IS NOT NULL)
            )
        )
    """)
    connection.executemany(
        f"""
        INSERT INTO main."{MANIFEST_TABLE}" (
            target, entity_id, profile_date, split, cutoff_date,
            runtime_household_id, ev_num, work_day
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.execute(
        f'CREATE INDEX idx_{MANIFEST_TABLE}_target_split_entity '
        f'ON "{MANIFEST_TABLE}" (target, split, entity_id)'
    )
    connection.execute(
        f'CREATE INDEX idx_{MANIFEST_TABLE}_runtime_household '
        f'ON "{MANIFEST_TABLE}" (target, ev_num, runtime_household_id)'
    )


def create_manifest() -> None:
    for database in (TRAINING_DB, CH_LOADS_DB, PSRC_DB, SOURCE_RUNTIME_DB):
        if not database.is_file():
            raise FileNotFoundError(f"Required database not found: {database}")

    connection = sqlite3.connect(TRAINING_DB)
    try:
        connection.execute("ATTACH DATABASE ? AS ch", (str(CH_LOADS_DB),))
        connection.execute("ATTACH DATABASE ? AS psrc", (str(PSRC_DB),))
        connection.execute(
            "ATTACH DATABASE ? AS runtime",
            (str(SOURCE_RUNTIME_DB),),
        )
        _require_tables(
            connection,
            "ch",
            {"load", "base_load_metadata"},
        )
        _require_tables(
            connection,
            "psrc",
            {"ev_metadata", "ev_status", "ev_at_charging_station"},
        )
        _require_tables(
            connection,
            "runtime",
            {"runtime_load_profiles", "psrc_runtime_profiles"},
        )

        rows = _build_load_rows(connection) + _build_ev_rows(connection)
        if not rows:
            raise RuntimeError("No longitudinal training manifest rows were created")
        connection.execute("BEGIN IMMEDIATE")
        try:
            _write_manifest(connection, rows)
            connection.commit()
        except Exception:
            connection.rollback()
            raise

        summary = connection.execute(
            f"""
            SELECT target, split, COUNT(*), COUNT(DISTINCT entity_id)
            FROM main."{MANIFEST_TABLE}"
            GROUP BY target, split
            ORDER BY target, split
            """
        ).fetchall()
        print(f"Created {MANIFEST_TABLE} in {TRAINING_DB}")
        for target, split, profile_count, entity_count in summary:
            print(
                f"{target} {split}: {profile_count} profiles "
                f"across {entity_count} entities"
            )
    finally:
        connection.close()


if __name__ == "__main__":
    create_manifest()
