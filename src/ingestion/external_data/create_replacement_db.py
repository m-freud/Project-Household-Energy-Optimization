
import sqlite3
from collections import Counter, defaultdict
import math
from pathlib import Path
import random

ROOT_DIR = Path(__file__).resolve().parents[3]
SQLITE_DIR = ROOT_DIR / "sqlite"
SOURCE_ORIGINAL_DB = SQLITE_DIR / "source_original.db"
SOURCE_RUNTIME_DB = SQLITE_DIR / "source_runtime.db"
CH_LOADS_DB = SQLITE_DIR / "staging" / "CH_loads.db"
DE_PV_DB = SQLITE_DIR / "staging" / "DE_pv_gen.db"
PSRC_DB = SQLITE_DIR / "staging" / "PSRC_ev_status.db"

TIME_SERIES_TABLES_TO_REPLACE = (
    "base_load",
    "pv_gen",
    "ev1_buy_price",
    "ev2_buy_price",
    "ev1_load",
    "ev2_load",
    "ev1_max_charge",
    "ev2_max_charge",
    "ev1_at_home",
    "ev2_at_home",
    "ev1_at_charging_station",
    "ev2_at_charging_station",
    "ev1_status",
    "ev2_status",
    "runtime_load_profiles",
    "runtime_pv_profiles",
    "psrc_runtime_profiles",
)

N_PLAYERS = 250
N_PERIODS = 96
PERIOD_HOURS = 0.25
LOAD_CP_ALLOWED_RANGES = {
    3.45: (2.3, 3.45),
    6.9: (3.45, 6.9),
    10.35: (6.9, 10.35),
}
RUNTIME_LOAD_SOURCE_COUNT = 10
RUNTIME_LOAD_DAYS_PER_SOURCE = 25
RUNTIME_LOAD_RANDOM_SEED = 42

def copy_source_original_db() -> None:
    """Rebuild source_runtime.db from source_original.db before replacing runtime data."""
    if not SOURCE_ORIGINAL_DB.is_file():
        raise FileNotFoundError(
            f"Original source database not found: {SOURCE_ORIGINAL_DB}"
        )
    SOURCE_RUNTIME_DB.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_RUNTIME_DB.unlink(missing_ok=True)
    src = sqlite3.connect(SOURCE_ORIGINAL_DB)
    dst = sqlite3.connect(SOURCE_RUNTIME_DB)
    try:
        src.backup(dst)
        tables = dst.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE '%\\_metadata' ESCAPE '\\'"
        ).fetchall()
        for (name,) in tables:
            dst.execute(f'DROP TABLE "{name}"')
        for table_name in TIME_SERIES_TABLES_TO_REPLACE:
            dst.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        dst.commit()
        dst.execute("VACUUM")
    finally:
        src.close()
        dst.close()

def load_pool_by_cp(
    ch_conn: sqlite3.Connection,
    initial_cps: dict[int, float],
    *,
    random_seed: int = RUNTIME_LOAD_RANDOM_SEED,
) -> dict[float, list[tuple[str, str]]]:
    """Choose 25 recent CP-compatible days from each of 10 runtime candidates."""
    target_counts = Counter(float(cp) for cp in initial_cps.values())
    cp_values = sorted(LOAD_CP_ALLOWED_RANGES)
    if set(target_counts) - set(cp_values):
        raise ValueError(
            f"Unsupported initial CP values: {sorted(set(target_counts) - set(cp_values))}"
        )
    if sum(target_counts.values()) != N_PLAYERS:
        raise ValueError(f"Expected {N_PLAYERS} initial CP values")

    source_ids = [
        str(row[0])
        for row in ch_conn.execute(
            "SELECT DISTINCT household_id FROM runtime_pool_by_cp ORDER BY household_id"
        )
    ]
    if len(source_ids) < RUNTIME_LOAD_SOURCE_COUNT:
        raise RuntimeError(
            f"Found {len(source_ids)} CH runtime source households; "
            f"need {RUNTIME_LOAD_SOURCE_COUNT}"
        )

    dates_by_source: dict[str, dict[float, list[str]]] = {}
    for source_id in source_ids:
        dates_by_cp = {cp: [] for cp in cp_values}
        rows = ch_conn.execute(
            """
            SELECT date, max_load
            FROM base_load_pool
            WHERE household_id = ?
            ORDER BY date DESC
            """,
            (source_id,),
        )
        for date, max_load in rows:
            load = float(max_load)
            for cp, (minimum, maximum) in LOAD_CP_ALLOWED_RANGES.items():
                if minimum < load <= maximum:
                    dates_by_cp[cp].append(str(date))
                    break
        dates_by_source[source_id] = dates_by_cp

    randomizer = random.Random(random_seed)
    randomizer.shuffle(source_ids)
    target_by_cp = {cp: target_counts.get(cp, 0) for cp in cp_values}

    # Track the first two CP totals; the third follows from 25 days per source.
    states: dict[tuple[int, int, int], list[tuple[str, tuple[int, int, int]]]] = {
        (0, 0, 0): []
    }
    target_state = (
        RUNTIME_LOAD_SOURCE_COUNT,
        target_by_cp[cp_values[0]],
        target_by_cp[cp_values[1]],
    )
    selected_sources = None
    for source_id in source_ids:
        capacities = [
            min(RUNTIME_LOAD_DAYS_PER_SOURCE, len(dates_by_source[source_id][cp]))
            for cp in cp_values
        ]
        allocations = []
        for first_count in range(
            min(capacities[0], target_by_cp[cp_values[0]]) + 1
        ):
            for second_count in range(
                min(
                    capacities[1],
                    target_by_cp[cp_values[1]],
                    RUNTIME_LOAD_DAYS_PER_SOURCE - first_count,
                )
                + 1
            ):
                third_count = (
                    RUNTIME_LOAD_DAYS_PER_SOURCE - first_count - second_count
                )
                if 0 <= third_count <= min(
                    capacities[2], target_by_cp[cp_values[2]]
                ):
                    allocations.append(
                        (first_count, second_count, third_count)
                    )

        additions: dict[
            tuple[int, int, int], list[tuple[str, tuple[int, int, int]]]
        ] = {}
        for (source_count, first_total, second_total), chosen in list(states.items()):
            if source_count == RUNTIME_LOAD_SOURCE_COUNT:
                continue
            for allocation in allocations:
                next_count = source_count + 1
                next_first = first_total + allocation[0]
                next_second = second_total + allocation[1]
                next_third = (
                    next_count * RUNTIME_LOAD_DAYS_PER_SOURCE
                    - next_first
                    - next_second
                )
                if (
                    next_first <= target_by_cp[cp_values[0]]
                    and next_second <= target_by_cp[cp_values[1]]
                    and next_third <= target_by_cp[cp_values[2]]
                ):
                    key = (next_count, next_first, next_second)
                    if key not in states and key not in additions:
                        additions[key] = chosen + [(source_id, allocation)]
        states.update(additions)
        if target_state in states:
            selected_sources = states[target_state]
            break

    if selected_sources is None:
        raise RuntimeError(
            "Could not select 10 CH source households with 25 valid days each "
            f"while preserving CP counts {dict(target_by_cp)}"
        )

    pool: dict[float, list[tuple[str, str]]] = {
        cp: [] for cp in cp_values
    }
    for source_id, allocation in selected_sources:
        for cp, count in zip(cp_values, allocation):
            pool[cp].extend(
                (source_id, date)
                for date in dates_by_source[source_id][cp][:count]
            )
    for cp, entries in pool.items():
        if len(entries) != target_by_cp[cp]:
            raise RuntimeError(f"Selected {len(entries)} CH profiles for CP {cp}")
        randomizer.shuffle(entries)
    return pool

def read_initial_cps(conn: sqlite3.Connection) -> dict[int, float]:
    rows = conn.execute("SELECT household_id, initial_cp FROM initial_cp").fetchall()
    return {int(pid): float(cp) for pid, cp in rows}

def read_ch_day(ch_conn: sqlite3.Connection, ch_household_id: str, date: str) -> list[float]:
    # CH player ids are numeric strings used as column names
    if not ch_household_id.isdigit():
        raise ValueError(f"Invalid CH player id: {ch_household_id}")
    rows = ch_conn.execute(
        f'SELECT "{ch_household_id}" FROM load WHERE substr(timestamp_utc, 1, 10) = ? ORDER BY period',
        (date,),
    ).fetchall()
    if len(rows) != N_PERIODS:
        raise ValueError(f"{ch_household_id} {date}: expected {N_PERIODS} rows, got {len(rows)}")
    return [r[0] for r in rows]

def ensure_base_load_table(conn: sqlite3.Connection) -> None:
    columns = ",\n  ".join(f'"{i}" REAL' for i in range(1, N_PLAYERS + 1))
    conn.execute(f'CREATE TABLE IF NOT EXISTS "base_load" (\n"period" INTEGER,\n  {columns}\n)')
    if conn.execute('SELECT COUNT(*) FROM "base_load"').fetchone()[0] == 0:
        conn.executemany(
            'INSERT INTO "base_load" (period) VALUES (?)',
            [(p,) for p in range(1, N_PERIODS + 1)],
        )

def replace_base_load() -> None:
    next_idx: dict[float, int] = defaultdict(int)

    conn = sqlite3.connect(SOURCE_RUNTIME_DB)
    ch_conn = sqlite3.connect(CH_LOADS_DB)
    try:
        initial_cps = read_initial_cps(conn)
        pool = load_pool_by_cp(ch_conn, initial_cps)
        ensure_base_load_table(conn)
        conn.execute("DROP TABLE IF EXISTS runtime_load_profiles")
        conn.execute("""
            CREATE TABLE runtime_load_profiles (
                household_id INTEGER PRIMARY KEY,
                source_household_id TEXT NOT NULL,
                date TEXT NOT NULL,
                init_cp REAL NOT NULL,
                UNIQUE (source_household_id, date)
            )
        """)

        selected_source_ids = {
            source_id for entries in pool.values() for source_id, _ in entries
        }
        print(
            f"Selected {RUNTIME_LOAD_DAYS_PER_SOURCE} days from each of "
            f"{len(selected_source_ids)} CH households, preserving CP quotas"
        )
        mapping_rows = []
        for household_id in range(1, N_PLAYERS + 1):
            cp = initial_cps[household_id]
            idx = next_idx[cp]
            if idx >= len(pool.get(cp, [])):
                raise RuntimeError(f"CP pool {cp} exhausted at player {household_id}")
            next_idx[cp] += 1
            ch_household_id, date = pool[cp][idx]

            values = read_ch_day(ch_conn, ch_household_id, date)
            conn.executemany(
                f'UPDATE "base_load" SET "{household_id}" = ? WHERE period = ?',
                [(v, p) for p, v in enumerate(values, start=1)],
            )
            mapping_rows.append(
                (household_id, ch_household_id, date, cp)
            )
            print(f"player {household_id:3d} (cp {cp}) <- CH {ch_household_id} {date}")
        conn.executemany(
            """
            INSERT INTO runtime_load_profiles
                (household_id, source_household_id, date, init_cp)
            VALUES (?, ?, ?, ?)
            """,
            mapping_rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
        ch_conn.close()

def replace_pv_gen() -> None:
    """Create pv_gen and populate PV players from the external runtime pool."""
    conn = sqlite3.connect(SOURCE_RUNTIME_DB)
    de_conn = sqlite3.connect(DE_PV_DB)
    orig_conn = sqlite3.connect(SOURCE_ORIGINAL_DB)
    try:
        targets = orig_conn.execute(
            "SELECT household_id, total_energy FROM pv_gen_metadata ORDER BY household_id"
        ).fetchall()
        pool = de_conn.execute(
            "SELECT household_id, date, total_energy, shift_periods "
            "FROM runtime_pool ORDER BY date"
        ).fetchall()
        if not targets:
            raise RuntimeError("pv_gen_metadata is empty")
        if not pool:
            raise RuntimeError("runtime_pool is empty")

        target_ids = {int(household_id) for household_id, _ in targets}
        invalid_target_ids = target_ids - set(range(1, N_PLAYERS + 1))
        if invalid_target_ids:
            raise ValueError(f"Invalid PV player IDs: {sorted(invalid_target_ids)}")

        columns = ",\n  ".join(
            f'"{household_id}" REAL' for household_id in range(1, N_PLAYERS + 1)
        )
        conn.execute('DROP TABLE IF EXISTS "pv_gen"')
        conn.execute(
            f'CREATE TABLE "pv_gen" ("period" INTEGER PRIMARY KEY,\n  {columns})'
        )
        player_columns = ", ".join(
            f'"{household_id}"' for household_id in range(1, N_PLAYERS + 1)
        )
        placeholders = ", ".join("?" for _ in range(N_PLAYERS + 1))
        conn.executemany(
            f'INSERT INTO "pv_gen" ("period", {player_columns}) VALUES ({placeholders})',
            [
                (period, *([0.0] * N_PLAYERS))
                for period in range(1, N_PERIODS + 1)
            ],
        )
        conn.execute("DROP TABLE IF EXISTS runtime_pv_profiles")
        conn.execute("""
            CREATE TABLE runtime_pv_profiles (
                household_id INTEGER PRIMARY KEY,
                source_household_id TEXT NOT NULL,
                date TEXT NOT NULL,
                shift_periods INTEGER NOT NULL
            )
        """)

        # cycle through the pool again once all days are used
        mapping_rows = []
        for i, (household_id, total_orig) in enumerate(targets):
            src_id, date, total_new, shift_periods = pool[i % len(pool)]
            if not src_id.replace("_", "").isalnum():
                raise ValueError(f"Invalid DE player id: {src_id}")
            rows = de_conn.execute(
                f'SELECT "{src_id}" FROM pv_gen WHERE substr(timestamp_utc, 1, 10) = ? ORDER BY period',
                (date,),
            ).fetchall()
            if len(rows) != N_PERIODS:
                raise ValueError(f"{src_id} {date}: expected {N_PERIODS} rows, got {len(rows)}")

            factor = 0.8
            shift = int(shift_periods)
            source_values = [row[0] for row in rows]
            conn.executemany(
                f'UPDATE "pv_gen" SET "{int(household_id)}" = ? WHERE period = ?',
                [
                    (
                        (
                            source_values[period - shift - 1]
                            if 1 <= period - shift <= N_PERIODS
                            else 0.0
                        )
                        * factor,
                        period,
                    )
                    for period in range(1, N_PERIODS + 1)
                ],
            )
            mapping_rows.append(
                (int(household_id), str(src_id), str(date), shift)
            )
            print(
                f"pv player {household_id:3d} <- DE {src_id} {date} "
                f"(shift {shift:+d}, x{factor:.3f})"
            )
        conn.executemany(
            """
            INSERT INTO runtime_pv_profiles
                (household_id, source_household_id, date, shift_periods)
            VALUES (?, ?, ?, ?)
            """,
            mapping_rows,
        )
        conn.commit()
    finally:
        conn.close()
        de_conn.close()
        orig_conn.close()

def _select_psrc_runtime_profiles(
    psrc_conn: sqlite3.Connection,
    *,
    random_seed: int = 42,
) -> dict[int, list[tuple[str, str]]]:
    candidates = [
        row[0]
        for row in psrc_conn.execute("""
            SELECT veh_id
            FROM ev_metadata
            GROUP BY veh_id
            HAVING COUNT(*) >= 180
            ORDER BY veh_id
        """)
    ]
    required_vehicles = 20
    if len(candidates) < required_vehicles:
        raise RuntimeError(
            f"Found {len(candidates)} PSRC vehicles with at least 180 days; "
            f"need {required_vehicles}"
        )

    rng = random.Random(random_seed)
    selected_vehicles = rng.sample(candidates, required_vehicles)
    profiles_by_ev: dict[int, list[tuple[str, str]]] = {}
    for ev_num, vehicles in (
        (1, selected_vehicles[:10]),
        (2, selected_vehicles[10:]),
    ):
        profiles: list[tuple[str, str]] = []
        for veh_id in vehicles:
            dates = [
                row[0]
                for row in psrc_conn.execute(
                    """
                    SELECT date
                    FROM ev_metadata
                    WHERE veh_id = ?
                    ORDER BY date DESC
                    LIMIT 25
                    """,
                    (veh_id,),
                )
            ]
            if len(dates) != 25:
                raise RuntimeError(
                    f"PSRC vehicle {veh_id} has only {len(dates)} days; need 25"
                )
            profiles.extend((str(veh_id), str(date)) for date in dates)
        rng.shuffle(profiles)
        profiles_by_ev[ev_num] = profiles
    return profiles_by_ev

def _read_psrc_day(
    psrc_conn: sqlite3.Connection,
    veh_id: str,
    date: str,
) -> tuple[list[int], list[int], float, bool]:
    status_rows = psrc_conn.execute(
        """
        SELECT period, status
        FROM ev_status
        WHERE veh_id = ? AND date = ?
        ORDER BY period
        """,
        (veh_id, date),
    ).fetchall()
    if [row[0] for row in status_rows] != list(range(1, N_PERIODS + 1)):
        raise ValueError(f"PSRC {veh_id} {date}: expected 96 ordered status periods")
    status = [int(row[1]) for row in status_rows]
    if any(value not in (0, 1, 2, 3) for value in status):
        raise ValueError(f"PSRC {veh_id} {date}: invalid status value")

    metadata_row = psrc_conn.execute(
        "SELECT work_day FROM ev_metadata WHERE veh_id = ? AND date = ?",
        (veh_id, date),
    ).fetchone()
    if metadata_row is None:
        raise ValueError(f"PSRC metadata missing for {veh_id} {date}")
    work_day = bool(metadata_row[0])

    station_rows = psrc_conn.execute(
        """
        SELECT period, at_charging_station
        FROM ev_at_charging_station
        WHERE veh_id = ? AND date = ?
        ORDER BY period
        """,
        (veh_id, date),
    ).fetchall()
    if work_day:
        if [row[0] for row in station_rows] != list(range(1, N_PERIODS + 1)):
            raise ValueError(
                f"PSRC work-day {veh_id} {date}: expected 96 charging-station periods"
            )
        at_station = [int(row[1]) for row in station_rows]
    else:
        if station_rows:
            raise ValueError(
                f"PSRC non-work-day {veh_id} {date} has charging-station rows"
            )
        at_station = [0] * N_PERIODS
    if any(value not in (0, 1) for value in at_station):
        raise ValueError(f"PSRC {veh_id} {date}: invalid charging-station flag")
    if any(bool(station) != (value == 3) for station, value in zip(at_station, status)):
        raise ValueError(
            f"PSRC {veh_id} {date}: status 3 must match charging-station flags"
        )

    distance_row = psrc_conn.execute(
        """
        SELECT SUM(dist_km)
        FROM ev_distances
        WHERE veh_id = ? AND date = ?
        """,
        (veh_id, date),
    ).fetchone()
    if distance_row is None or distance_row[0] is None:
        raise ValueError(f"PSRC trip distances missing for {veh_id} {date}")
    total_distance = float(distance_row[0])
    if not math.isfinite(total_distance) or total_distance < 0:
        raise ValueError(f"PSRC {veh_id} {date}: invalid total trip distance")
    return status, at_station, total_distance, work_day

def _write_runtime_profile_table(
    conn: sqlite3.Connection,
    table_name: str,
    profiles: dict[int, list[int | float]],
    *,
    sql_type: str,
) -> None:
    if set(profiles) != set(range(1, N_PLAYERS + 1)):
        raise ValueError(f"{table_name} must contain profiles for players 1..{N_PLAYERS}")
    if any(len(values) != N_PERIODS for values in profiles.values()):
        raise ValueError(f"{table_name} profiles must contain {N_PERIODS} periods")

    profile_columns = [str(household_id) for household_id in range(1, N_PLAYERS + 1)]
    definitions = ", ".join(f'"{column}" {sql_type}' for column in profile_columns)
    selected_columns = ", ".join(f'"{column}"' for column in profile_columns)
    placeholders = ", ".join("?" for _ in range(N_PLAYERS + 1))
    conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    conn.execute(
        f'CREATE TABLE "{table_name}" '
        f'("period" INTEGER PRIMARY KEY, {definitions})'
    )
    conn.executemany(
        f'INSERT INTO "{table_name}" ("period", {selected_columns}) '
        f'VALUES ({placeholders})',
        [
            (
                period,
                *(profiles[household_id][period - 1]
                  for household_id in range(1, N_PLAYERS + 1)),
            )
            for period in range(1, N_PERIODS + 1)
        ],
    )

def replace_psrc_runtime_profiles() -> None:
    if not PSRC_DB.is_file():
        raise FileNotFoundError(f"PSRC staging database not found: {PSRC_DB}")

    conn = sqlite3.connect(SOURCE_RUNTIME_DB)
    psrc_conn = sqlite3.connect(PSRC_DB)
    try:
        assignments = _select_psrc_runtime_profiles(psrc_conn)
        conn.execute("DROP TABLE IF EXISTS psrc_runtime_profiles")
        conn.execute("""
            CREATE TABLE psrc_runtime_profiles (
                ev_num INTEGER NOT NULL CHECK (ev_num IN (1, 2)),
                household_id INTEGER NOT NULL,
                veh_id TEXT NOT NULL,
                date TEXT NOT NULL,
                work_day INTEGER NOT NULL CHECK (work_day IN (0, 1)),
                PRIMARY KEY (ev_num, household_id),
                UNIQUE (ev_num, veh_id, date)
            )
        """)

        for ev_num, source_profiles in assignments.items():
            if len(source_profiles) != N_PLAYERS:
                raise RuntimeError(
                    f"PSRC EV{ev_num}: expected {N_PLAYERS} profiles, "
                    f"got {len(source_profiles)}"
                )
            vehicle_table = f"ev{ev_num}"
            consumption_by_player = {
                int(household_id): float(consumption_per_km)
                for household_id, consumption_per_km in conn.execute(
                    f'SELECT household_id, consumption_per_km '
                    f'FROM "{vehicle_table}" ORDER BY household_id'
                )
            }
            if set(consumption_by_player) != set(range(1, N_PLAYERS + 1)):
                raise ValueError(
                    f"{vehicle_table} must contain consumption rates for players "
                    f"1..{N_PLAYERS}"
                )

            status_by_player: dict[int, list[int]] = {}
            station_by_player: dict[int, list[int]] = {}
            load_by_player: dict[int, list[float]] = {}
            mapping_rows = []
            for household_id, (veh_id, date) in enumerate(source_profiles, start=1):
                status, at_station, total_distance, work_day = _read_psrc_day(
                    psrc_conn, veh_id, date
                )
                consumption_per_km = consumption_by_player[household_id]
                if not math.isfinite(consumption_per_km) or consumption_per_km < 0:
                    raise ValueError(
                        f"EV{ev_num} player {household_id} has invalid "
                        "consumption_per_km"
                    )

                driving_periods = sum(value == 1 for value in status)
                if driving_periods == 0 and total_distance > 0:
                    raise ValueError(
                        f"PSRC {veh_id} {date} has distance but no driving periods"
                    )
                driving_power = (
                    total_distance * consumption_per_km / 1000
                    / (driving_periods * PERIOD_HOURS)
                    if driving_periods
                    else 0.0
                )

                status_by_player[household_id] = status
                station_by_player[household_id] = at_station
                load_by_player[household_id] = [
                    driving_power if value == 1 else 0.0 for value in status
                ]
                mapping_rows.append(
                    (ev_num, household_id, veh_id, date, int(work_day))
                )

            _write_runtime_profile_table(
                conn, f"ev{ev_num}_status", status_by_player, sql_type="INTEGER"
            )
            _write_runtime_profile_table(
                conn,
                f"ev{ev_num}_at_home",
                {
                    household_id: [int(value == 0) for value in status]
                    for household_id, status in status_by_player.items()
                },
                sql_type="INTEGER",
            )
            _write_runtime_profile_table(
                conn,
                f"ev{ev_num}_at_charging_station",
                station_by_player,
                sql_type="INTEGER",
            )
            _write_runtime_profile_table(
                conn,
                f"ev{ev_num}_load",
                load_by_player,
                sql_type="REAL",
            )
            conn.executemany(
                """
                INSERT INTO psrc_runtime_profiles
                    (ev_num, household_id, veh_id, date, work_day)
                VALUES (?, ?, ?, ?, ?)
                """,
                mapping_rows,
            )

        conn.commit()
        print(
            "Selected 20 PSRC vehicles with at least 180 days; "
            "assigned 25 latest days per vehicle across EV1/EV2 runtime households"
        )
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
        psrc_conn.close()

def _replace_ev_max_charge(ev_num: int, has_station: bool) -> None:
    conn = sqlite3.connect(SOURCE_RUNTIME_DB)
    try:
        expected_profile_columns = [
            str(household_id) for household_id in range(1, N_PLAYERS + 1)
        ]
        home_columns = [
            row[1] for row in conn.execute('PRAGMA table_info("ev{}_at_home")'.format(ev_num))
        ]
        if home_columns != ["period", *expected_profile_columns]:
            raise ValueError(f"ev{ev_num}_at_home must contain periods and players 1..{N_PLAYERS}")

        station_table = f"ev{ev_num}_at_charging_station"
        station_columns = [
            row[1] for row in conn.execute(f'PRAGMA table_info("{station_table}")')
        ]
        if station_columns != ["period", *expected_profile_columns]:
            raise ValueError(
                f"{station_table} must contain periods and players 1..{N_PLAYERS}"
            )

        home_rows = conn.execute(
            f'SELECT * FROM "ev{ev_num}_at_home" ORDER BY "period"'
        ).fetchall()
        station_rows = conn.execute(
            f'SELECT * FROM "{station_table}" ORDER BY "period"'
        ).fetchall()
        expected_periods = list(range(1, N_PERIODS + 1))
        if (
            len(home_rows) != N_PERIODS
            or [row[0] for row in home_rows] != expected_periods
            or len(station_rows) != N_PERIODS
            or [row[0] for row in station_rows] != expected_periods
        ):
            raise ValueError(
                f"EV{ev_num} availability tables must contain periods 1..{N_PERIODS}"
            )

        home_rate_rows = conn.execute(
            'SELECT "household_id", "max_home_charge" '
            'FROM "max_home_charge" ORDER BY "household_id"'
        ).fetchall()
        home_rates = {
            int(household_id): float(rate)
            for household_id, rate in home_rate_rows
            if rate is not None
        }
        if set(home_rates) != set(range(1, N_PLAYERS + 1)):
            raise ValueError(
                f"max_home_charge must contain non-null values for players 1..{N_PLAYERS}"
            )

        station_rates = {household_id: 0.0 for household_id in range(1, N_PLAYERS + 1)}
        if has_station:
            station_rows_by_player = conn.execute(
                f'SELECT "household_id", "station_max_charge" '
                f'FROM "ev{ev_num}" ORDER BY "household_id"'
            ).fetchall()
            station_rates = {
                int(household_id): float(rate)
                for household_id, rate in station_rows_by_player
                if rate is not None
            }
            if set(station_rates) != set(range(1, N_PLAYERS + 1)):
                raise ValueError(
                    f"ev{ev_num}.station_max_charge must contain non-null values "
                    f"for players 1..{N_PLAYERS}"
                )

        for household_id in range(1, N_PLAYERS + 1):
            for field, rates in (
                ("home", home_rates),
                ("station", station_rates),
            ):
                rate = rates[household_id]
                if not math.isfinite(rate) or rate < 0:
                    raise ValueError(
                        f"EV{ev_num} player {household_id} has invalid {field} charge rate"
                    )

        result_rows = []
        for home_row, station_row in zip(home_rows, station_rows):
            values = []
            for index, household_id in enumerate(range(1, N_PLAYERS + 1), start=1):
                at_home = home_row[index]
                at_station = station_row[index]
                if at_home not in (0, 1) or at_station not in (0, 1):
                    raise ValueError(
                        f"EV{ev_num} availability values must be 0 or 1"
                    )
                if at_home and at_station:
                    raise ValueError(
                        f"EV{ev_num} player {household_id} cannot be home and at a station "
                        f"in period {home_row[0]}"
                    )
                values.append(
                    home_rates[household_id] if at_home
                    else station_rates[household_id] if at_station
                    else 0.0
                )
            result_rows.append((home_row[0], *values))

        profile_definitions = ", ".join(
            f'"{household_id}" REAL' for household_id in range(1, N_PLAYERS + 1)
        )
        table_name = f"ev{ev_num}_max_charge"
        placeholders = ", ".join("?" for _ in range(N_PLAYERS + 1))
        conn.execute("BEGIN")
        conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        conn.execute(
            f'CREATE TABLE "{table_name}" '
            f'("period" INTEGER PRIMARY KEY, {profile_definitions})'
        )
        conn.executemany(
            f'INSERT INTO "{table_name}" VALUES ({placeholders})',
            result_rows,
        )
        conn.commit()
        print(f"Created {table_name} from home and station charging limits")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def replace_ev1_max_charge() -> None:
    """Use home charging limits and EV1 public-station rates by location."""
    _replace_ev_max_charge(1, has_station=True)

def replace_ev2_max_charge() -> None:
    """Use EV2 home and PSRC workplace-station charging limits."""
    _replace_ev_max_charge(2, has_station=True)

def _replace_ev_buy_price(ev_num: int, has_station: bool) -> None:
    conn = sqlite3.connect(SOURCE_RUNTIME_DB)
    try:
        expected_profile_columns = [
            str(household_id) for household_id in range(1, N_PLAYERS + 1)
        ]
        buy_price_columns = [
            row[1] for row in conn.execute('PRAGMA table_info("buy_price")')
        ]
        expected_columns = ["period", *expected_profile_columns]
        if buy_price_columns != expected_columns:
            raise ValueError(
                f"buy_price must contain periods and players 1..{N_PLAYERS}"
            )

        home_table = f"ev{ev_num}_at_home"
        station_table = f"ev{ev_num}_at_charging_station"
        for table_name in (home_table, station_table):
            columns = [
                row[1] for row in conn.execute(f'PRAGMA table_info("{table_name}")')
            ]
            if columns != expected_columns:
                raise ValueError(
                    f"{table_name} must contain periods and players 1..{N_PLAYERS}"
                )

        selected_columns = ", ".join(f'"{household_id}"' for household_id in range(1, N_PLAYERS + 1))
        buy_price_rows = conn.execute(
            f'SELECT "period", {selected_columns} FROM "buy_price" ORDER BY "period"'
        ).fetchall()
        home_rows = conn.execute(
            f'SELECT "period", {selected_columns} FROM "{home_table}" ORDER BY "period"'
        ).fetchall()
        station_rows = conn.execute(
            f'SELECT "period", {selected_columns} FROM "{station_table}" ORDER BY "period"'
        ).fetchall()
        expected_periods = list(range(1, N_PERIODS + 1))
        for table_name, rows in (
            ("buy_price", buy_price_rows),
            (home_table, home_rows),
            (station_table, station_rows),
        ):
            if len(rows) != N_PERIODS or [row[0] for row in rows] != expected_periods:
                raise ValueError(f"{table_name}: expected periods 1..{N_PERIODS}")

        station_prices = {household_id: 0.0 for household_id in range(1, N_PLAYERS + 1)}
        if has_station:
            price_rows = conn.execute(
                f'SELECT "household_id", "station_price" '
                f'FROM "ev{ev_num}" ORDER BY "household_id"'
            ).fetchall()
            station_prices = {
                int(household_id): float(price)
                for household_id, price in price_rows
                if price is not None
            }
            if set(station_prices) != set(range(1, N_PLAYERS + 1)):
                raise ValueError(
                    f"ev{ev_num}.station_price must contain non-null values "
                    f"for players 1..{N_PLAYERS}"
                )

        for household_id, price in station_prices.items():
            if not math.isfinite(price) or price < 0:
                raise ValueError(
                    f"EV{ev_num} player {household_id} has invalid station price"
                )

        result_rows = []
        for buy_row, home_row, station_row in zip(
            buy_price_rows, home_rows, station_rows
        ):
            values = []
            for index, household_id in enumerate(range(1, N_PLAYERS + 1), start=1):
                home_price = buy_row[index]
                at_home = home_row[index]
                at_station = station_row[index]
                if home_price is None or not math.isfinite(float(home_price)):
                    raise ValueError(
                        f"buy_price contains an invalid value in period {buy_row[0]}, "
                        f"player {household_id}"
                    )
                if at_home not in (0, 1) or at_station not in (0, 1):
                    raise ValueError(
                        f"EV{ev_num} availability values must be 0 or 1"
                    )
                if at_home and at_station:
                    raise ValueError(
                        f"EV{ev_num} player {household_id} cannot be home and at a station "
                        f"in period {buy_row[0]}"
                    )
                values.append(
                    float(home_price) if at_home
                    else station_prices[household_id] if at_station
                    else 0.0
                )
            result_rows.append((buy_row[0], *values))

        table_name = f"ev{ev_num}_buy_price"
        profile_definitions = ", ".join(
            f'"{household_id}" REAL' for household_id in range(1, N_PLAYERS + 1)
        )
        placeholders = ", ".join("?" for _ in range(N_PLAYERS + 1))
        conn.execute("BEGIN")
        conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        conn.execute(
            f'CREATE TABLE "{table_name}" '
            f'("period" INTEGER PRIMARY KEY, {profile_definitions})'
        )
        conn.executemany(
            f'INSERT INTO "{table_name}" VALUES ({placeholders})',
            result_rows,
        )
        conn.commit()
        print(f"Created {table_name} from home and station prices")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def replace_ev1_buy_price() -> None:
    """Use household prices at home and each EV1's static station price."""
    _replace_ev_buy_price(1, has_station=True)

def replace_ev2_buy_price() -> None:
    """Use household prices at home and EV2's configured station tariff."""
    _replace_ev_buy_price(2, has_station=True)

def main():
    print("Ingesting load profiles")
    copy_source_original_db()
    replace_base_load()
    replace_pv_gen()
    replace_psrc_runtime_profiles()
    replace_ev1_max_charge()
    replace_ev2_max_charge()
    replace_ev1_buy_price()
    replace_ev2_buy_price()

if __name__ == "__main__":
    main()
