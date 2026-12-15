import sqlite3
import re
import pandas as pd
from src.runtime_config import RuntimeConfig

def create_init_source_connection():
    database_path = RuntimeConfig.INIT_SOURCE_SQLITE_PATH
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(database_path)


def create_source_connection():
    return sqlite3.connect(RuntimeConfig.SOURCE_SQLITE_PATH)


def create_results_connection():
    return sqlite3.connect(RuntimeConfig.RESULTS_SQLITE_PATH)


def create_forecasts_connection():
    return sqlite3.connect(RuntimeConfig.FORECASTS_SQLITE_PATH)


def get_sqlite_cursor():
    return create_source_connection().cursor()

init_source_conn = create_init_source_connection()
init_source_cursor = get_sqlite_cursor()

source_sqlite_conn = create_source_connection()
source_sqlite_cursor = get_sqlite_cursor()

RESULT_TIMESERIES_TABLES = {
    "net_load",
    "net_cost",
    "total_consumption",
    "total_cost",
    "bess_soc",
    "bess_power",
    "ev1_soc",
    "ev1_power",
    "ev2_soc",
    "ev2_power",
}


def _is_safe_identifier(value: str) -> bool:
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", value))


def load_series(
    table_name: str,
    household_id: int,
    scenario_name: str | None = None,
    policy_name: str | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    if not _is_safe_identifier(table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    database_path = (
        RuntimeConfig.RESULTS_SQLITE_PATH
        if table_name in RESULT_TIMESERIES_TABLES
        else RuntimeConfig.SOURCE_SQLITE_PATH
    )

    with sqlite3.connect(database_path) as conn:
        try:
            table_info = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        except sqlite3.OperationalError:
            return pd.DataFrame()

        if not table_info:
            return pd.DataFrame()

        columns = [row[1] for row in table_info]

        try:
            if "household_id" in columns and "value" in columns:
                where_clauses = ["household_id = ?"]
                params: list[object] = [household_id]

                if scenario_name is not None and "scenario" in columns:
                    where_clauses.append("scenario = ?")
                    params.append(scenario_name)

                if policy_name is not None and "policy" in columns:
                    where_clauses.append("policy = ?")
                    params.append(policy_name)

                if run_id is not None and table_name in RESULT_TIMESERIES_TABLES:
                    if "run_id" not in columns:
                        return pd.DataFrame()
                    where_clauses.append("run_id = ?")
                    params.append(run_id)

                query = f"""
                    SELECT period, value
                    FROM {table_name}
                    WHERE {' AND '.join(where_clauses)}
                    ORDER BY period
                """
                result = pd.read_sql_query(query, conn, params=params)
            else:
                player_col = str(household_id)
                if player_col not in columns:
                    return pd.DataFrame()

                if "period" in columns:
                    query = f"""
                        SELECT period, "{player_col}" AS value
                        FROM {table_name}
                        ORDER BY period
                    """
                else:
                    query = f"""
                        SELECT "{player_col}" AS value
                        FROM {table_name}
                    """

                result = pd.read_sql_query(query, conn)
        except (pd.errors.DatabaseError, sqlite3.OperationalError):
            return pd.DataFrame()

    if result.empty:
        return result

    if "period" in result.columns:
        # Use zero-based hour axis so period 1 is shown at 0.0h.
        result["hour"] = (result["period"] - 1) / 4.0

    return result


def load_attribute(table_name: str, household_id: int, attribute_name: str):
    if not _is_safe_identifier(table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    if not _is_safe_identifier(attribute_name):
        raise ValueError(f"Invalid attribute name: {attribute_name}")

    with sqlite3.connect(RuntimeConfig.SOURCE_SQLITE_PATH) as conn:
        try:
            row = conn.execute(
                f"SELECT {attribute_name} FROM {table_name} WHERE household_id = ? LIMIT 1",
                (household_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return None

    if row is None:
        return None

    return row[0]


def load_avg_profile(
    policy_name: str,
    scenario_name: str,
    table_name: str,
    run_id: str | None = None,
) -> pd.DataFrame:
    if not _is_safe_identifier(table_name):
        raise ValueError(f"Invalid table name: {table_name}")
    
    with create_results_connection() as conn:
        try:
            run_filter = " AND run_id = ?" if run_id is not None else ""
            params = (
                (policy_name, scenario_name, run_id)
                if run_id is not None
                else (policy_name, scenario_name)
            )
            result = pd.read_sql_query(
                    f"""
                    SELECT period, AVG(value) AS value
                    FROM {table_name}
                    WHERE policy = ? AND scenario = ?{run_filter}
                    AND household_id IN (
                        SELECT household_id
                        FROM results
                        WHERE scenario = ?{run_filter}
                        GROUP BY household_id
                        HAVING COUNT(*) = SUM(
                            CASE WHEN
                                COALESCE(target_met_all_bess, 1) = 1
                                AND COALESCE(target_met_all_ev1, 1) = 1
                                AND COALESCE(target_met_all_ev2, 1) = 1
                            THEN 1 ELSE 0 END
                        )
                    )
                    GROUP BY period
                    ORDER BY period
                    """,
                    conn,
                    params=(
                        (policy_name, scenario_name, run_id, scenario_name, run_id)
                        if run_id is not None
                        else (policy_name, scenario_name, scenario_name)
                    ),
                )
        except (pd.errors.DatabaseError, sqlite3.OperationalError):
            return pd.DataFrame()

    if result.empty:
        return result

    result["policy"] = policy_name
    result["hour"] = (result["period"] - 1) / 4.0
    return result


def load_run_ids() -> list[str]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                """
                SELECT run_id
                FROM (
                    SELECT DISTINCT CAST(run_id AS TEXT) AS run_id
                    FROM results
                    WHERE run_id IS NOT NULL AND TRIM(run_id) <> ''
                )
                ORDER BY CAST(run_id AS INTEGER) DESC, run_id DESC
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_scenarios_for_run(run_id: str) -> list[str]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                """
                SELECT DISTINCT scenario
                FROM results
                WHERE run_id = ?
                ORDER BY scenario
                """,
                (run_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_policies_for_run(run_id: str, scenario_name: str) -> list[str]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                """
                SELECT DISTINCT policy
                FROM results
                WHERE run_id = ? AND scenario = ?
                ORDER BY policy
                """,
                (run_id, scenario_name),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_household_ids_for_run(run_id: str, scenario_name: str) -> list[int]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                """
                SELECT DISTINCT household_id
                FROM results
                WHERE run_id = ? AND scenario = ?
                ORDER BY household_id
                """,
                (run_id, scenario_name),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_source_avg_profile(table_name: str) -> pd.DataFrame:
    """Load mean profile across all source household columns for ingestion tables.

    Expected input shape for source tables is one row per period and one column per
    household id (e.g. "1", "2", ...), plus optional "period".
    """

    if not _is_safe_identifier(table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    with sqlite3.connect(RuntimeConfig.SOURCE_SQLITE_PATH) as conn:
        try:
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        except (pd.errors.DatabaseError, sqlite3.OperationalError):
            return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    period_col = "period" if "period" in df.columns else None
    value_columns: list[str] = []
    for column in df.columns:
        if period_col is not None and column == period_col:
            continue
        # Restrict to likely household-id columns to avoid accidental metadata.
        if str(column).isdigit():
            value_columns.append(column)

    if not value_columns:
        return pd.DataFrame()

    numeric_values = df[value_columns].apply(pd.to_numeric, errors="coerce")
    if numeric_values.empty:
        return pd.DataFrame()

    if table_name == "pv_gen":
        # use only households with pv
        try:
            with sqlite3.connect(RuntimeConfig.SOURCE_SQLITE_PATH) as conn:
                pv_households = pd.read_sql_query(
                    """
                    SELECT household_id
                    FROM player_pv_bess
                    WHERE has_pv = 1
                    ORDER BY household_id
                    """,
                    conn,
                )
        except (pd.errors.DatabaseError, sqlite3.OperationalError):
            pv_households = pd.DataFrame()

        if not pv_households.empty:
            pv_columns = [str(household_id) for household_id in pv_households["household_id"].tolist()]
            selected_columns = [column for column in value_columns if column in pv_columns]
            if selected_columns:
                numeric_values = df[selected_columns].apply(pd.to_numeric, errors="coerce")

    result = pd.DataFrame()
    if period_col is not None:
        result["period"] = pd.to_numeric(df[period_col], errors="coerce")
    else:
        result["period"] = pd.RangeIndex(start=1, stop=len(df) + 1, step=1)

    result["value"] = numeric_values.mean(axis=1, skipna=True)
    result = result.dropna(subset=["period", "value"]).copy()
    if result.empty:
        return pd.DataFrame()

    result["period"] = result["period"].astype(int)
    result = result.sort_values("period")
    result["hour"] = (result["period"] - 1) / 4.0
    return result


def load_policies() -> list[str]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                "SELECT DISTINCT policy FROM results ORDER BY policy"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_scenarios() -> list[str]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                "SELECT DISTINCT scenario FROM results ORDER BY scenario"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_household_ids_from_results() -> list[int]:
    with create_results_connection() as conn:
        try:
            rows = conn.execute(
                "SELECT DISTINCT household_id FROM results ORDER BY household_id"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [row[0] for row in rows]


def load_source_household_ids() -> list[int]:
    """Load household ids directly from source ingestion tables.

    This supports dashboard views that don't require simulation result rows.
    """

    with sqlite3.connect(RuntimeConfig.SOURCE_SQLITE_PATH) as conn:
        # Prefer fixed_costs as it should have one row per player.
        try:
            rows = conn.execute(
                "SELECT DISTINCT household_id FROM fixed_costs ORDER BY household_id"
            ).fetchall()
            if rows:
                return [row[0] for row in rows]
        except sqlite3.OperationalError:
            pass

        # Fallback for partially ingested datasets.
        try:
            rows = conn.execute(
                "SELECT DISTINCT household_id FROM player_pv_bess ORDER BY household_id"
            ).fetchall()
            return [row[0] for row in rows]
        except sqlite3.OperationalError:
            return []


def load_household_result(
    household_id: int,
    scenario_name: str,
    policy_name: str,
    run_id: str | None = None,
) -> pd.DataFrame:
    with create_results_connection() as conn:
        try:
            run_filter = " AND run_id = ?" if run_id is not None else ""
            params = (
                (household_id, scenario_name, policy_name, run_id)
                if run_id is not None
                else (household_id, scenario_name, policy_name)
            )
            result = pd.read_sql_query(
                f"""
                SELECT *
                FROM results
                WHERE household_id = ? AND scenario = ? AND policy = ?{run_filter}
                ORDER BY rowid DESC
                LIMIT 1
                """,
                conn,
                params=params,
            )
        except (pd.errors.DatabaseError, sqlite3.OperationalError):
            return pd.DataFrame()

    return result


def fetch_timeseries(sqlite_cursor, household_id, table_name) -> list[float]:
    data = sqlite_cursor.execute(
        f'''
        SELECT "{household_id}" as value
        FROM {table_name}
        ''',
    ).fetchall()

    return [row[0] for row in data]


def fetch_multiple_timeseries(sqlite_cursor, household_id, measurements) -> dict[str, list[float]]:
    timeseries_data = {measurement: [] for measurement in measurements}
    for measurement in measurements:
        data = fetch_timeseries(sqlite_cursor, household_id, measurement)
        timeseries_data[measurement] = data

    return timeseries_data


if __name__ == "__main__":
    # Example usage
    household_id = 12
    measurement = 'base_load'
    result = load_household_result(household_id, "default_scenario", "no_control")
    print(result)