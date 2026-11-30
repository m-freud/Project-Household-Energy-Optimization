"""Explore household-personalized load forecasting against the bigtest2 split.

This is deliberately isolated from the production ingestion/training pipeline.
It creates a new SQLite database and writes all experiment artifacts below this
directory. Existing source databases, models, and feature Parquets are read-only.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = Path(__file__).resolve().parent
TRAINING_DB = ROOT / "sqlite" / "source_runtime_training.db"
INTRA_DB = ROOT / "sqlite" / "source_runtime_intra_load.db"
FEATURE_DIR = ROOT / "training" / "features" / "feature_parquets" / "load"
LEGACY_SINGLE = ROOT / "models" / "load" / "single_step" / "single_step.json"
LEGACY_ANCHORS = ROOT / "models" / "load" / "per_horizon_single_step"
ANCHORS = (1, 2, 4, 8, 16, 32, 64)
PERIODS = 96
SEED = 42
PARAMS = {
    "learning_rate": 0.02,
    "max_depth": 3,
    "n_estimators": 100,
    "objective": "reg:squarederror",
    "random_state": SEED,
    "n_jobs": -1,
}
IDENTIFIER_COLUMNS = {"profile_id", "household_id", "date"}
TARGET_RE = re.compile(r"y\d+")

sys.path.insert(0, str(ROOT))
from src.simulation.controllers.mpc.predictors.ml.anchored.helpers._anchored_prediction import (  # noqa: E402
    predict_anchored,
)
from src.simulation.controllers.mpc.predictors.ml.shared_helpers._base_load import (  # noqa: E402
    _build_base_load_features,
)
from training.features.base_load_features import _add_base_load_features  # noqa: E402


def _load_parquets(split: str) -> pd.DataFrame:
    paths = sorted((FEATURE_DIR / split).glob("ch_load_features_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No {split} feature Parquets in {FEATURE_DIR / split}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def _complete_dates(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT substr(timestamp_utc,1,10), COUNT(DISTINCT period), "
        "MIN(period), MAX(period) FROM load "
        "WHERE substr(timestamp_utc,1,10) >= '2023-01-01' "
        "GROUP BY 1 ORDER BY 1"
    ).fetchall()
    return [
        str(day)
        for day, count, minimum, maximum in rows
        if count == PERIODS and minimum == 1 and maximum == PERIODS
    ]


def _feature_day(
    connection: sqlite3.Connection, household_id: str, day: str
) -> pd.DataFrame | None:
    rows = connection.execute(
        f'SELECT period, "{household_id}" FROM load '
        "WHERE substr(timestamp_utc,1,10)=? ORDER BY period",
        (day,),
    ).fetchall()
    if len(rows) != PERIODS or any(value is None for _, value in rows):
        return None
    frame = pd.DataFrame(
        {
            "timestep": [int(period) for period, _ in rows],
            "household_id": int(household_id),
            "date": day,
            "profile_id": f"{household_id}-{day}",
            "base_load": [float(value) for _, value in rows],
        }
    )
    frame = _add_base_load_features(
        frame,
        group_cols=("household_id", "date"),
        target_fill_value=-1.0,
    )
    weekday = date.fromisoformat(day).weekday()
    frame["day_of_week"] = weekday
    frame["is_weekend"] = int(weekday >= 5)
    grouped = frame.groupby(["household_id", "date"])["base_load"]
    targets = {
        f"y{offset}": grouped.shift(-offset).fillna(-1.0)
        for offset in range(1, PERIODS)
    }
    frame = pd.concat([frame, pd.DataFrame(targets, index=frame.index)], axis=1)
    frame["next_value"] = frame["y1"]
    return frame


def _prepare_official_splits(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the existing bigtest2 profile split, adding calendar features."""
    for frame in (train, test):
        frame["date"] = frame["date"].astype(str)
        dow = pd.to_datetime(frame["date"]).dt.dayofweek
        frame["day_of_week"] = dow.astype(int)
        frame["is_weekend"] = (dow >= 5).astype(int)
    return train, test


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        col for col in frame.select_dtypes(include="number").columns
        if col not in IDENTIFIER_COLUMNS
        and col != "next_value"
        and not TARGET_RE.fullmatch(col)
    ]


def _fit_single(frame: pd.DataFrame, features: list[str]) -> XGBRegressor:
    rows = frame["next_value"].ne(-1)
    model = XGBRegressor(**PARAMS)
    model.fit(frame.loc[rows, features], frame.loc[rows, "next_value"])
    return model


def _fit_anchors(frame: pd.DataFrame, features: list[str]) -> dict[int, XGBRegressor]:
    bank: dict[int, XGBRegressor] = {}
    for offset in ANCHORS:
        target = f"y{offset}"
        rows = frame[target].ne(-1)
        model = XGBRegressor(**PARAMS)
        model.fit(frame.loc[rows, features], frame.loc[rows, target])
        bank[offset] = model
    return bank


def _model_features(model: XGBRegressor, fallback: list[str]) -> list[str]:
    return list(model.get_booster().feature_names or fallback)


def _predict_step(
    model: XGBRegressor,
    current_timestep: int,
    value: float,
    history: list[float],
    weekday: int,
) -> float:
    names = _model_features(model, [])
    row: dict[str, float | int] = _build_base_load_features(
        current_timestep=current_timestep,
        current_base_load=value,
        base_load_history=history,
        required_features=names,
    )
    row["day_of_week"] = weekday
    row["is_weekend"] = int(weekday >= 5)
    missing = [name for name in names if name not in row]
    if missing:
        raise ValueError(f"Cannot build model input features: {missing}")
    return float(model.predict(pd.DataFrame([[row[name] for name in names]], columns=names)[names])[0])


def _rollout_single(
    model: XGBRegressor, values: list[float], weekday: int, features: list[str]
) -> list[float]:
    prediction = [float(values[0])]
    history: list[float] = []
    current = float(values[0])
    for timestep in range(1, PERIODS):
        current = _predict_step(model, timestep, current, history, weekday)
        prediction.append(current)
        history.append(prediction[-2])
    return prediction


def _rollout_anchored(
    bank: dict[int, XGBRegressor],
    values: list[float],
    day: str,
    interpolation: str,
) -> list[float]:
    names = _model_features(next(iter(bank.values())), [])
    weekday = date.fromisoformat(day).weekday()

    def build_features(timestep: int, value: float, history: list[float]) -> dict[str, Any]:
        row = _build_base_load_features(
            current_timestep=timestep,
            current_base_load=value,
            base_load_history=history,
            required_features=names,
        )
        row["day_of_week"] = weekday
        row["is_weekend"] = int(weekday >= 5)
        return row

    return predict_anchored(
        model_bank=bank,
        current_timestep=1,
        current_value=float(values[0]),
        history=[],
        horizon=PERIODS,
        model_features=names,
        feature_builder=build_features,
        interpolation=interpolation,
        task="regression",
    )


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a - b))))


def _create_experiment_db(train_profiles: pd.DataFrame, test_profiles: pd.DataFrame, overwrite: bool) -> None:
    if INTRA_DB.exists() and not overwrite:
        raise FileExistsError(
            f"{INTRA_DB} already exists. Refusing to replace it; pass --overwrite "
            "to rebuild this experiment-owned database."
        )
    if overwrite:
        INTRA_DB.unlink(missing_ok=True)
    if not TRAINING_DB.is_file():
        raise FileNotFoundError(TRAINING_DB)
    src = sqlite3.connect(TRAINING_DB)
    dst = sqlite3.connect(INTRA_DB)
    try:
        src.backup(dst)
        dst.execute(
            "CREATE TABLE experiment_manifest (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        dst.executemany(
            "INSERT INTO experiment_manifest VALUES (?,?)",
            [
                ("source_database", str(TRAINING_DB.relative_to(ROOT))),
                ("split", "existing bigtest2 feature-parquet train/test profiles"),
                ("weekday_feature", "day_of_week (Monday=0) and is_weekend"),
                ("anchors", json.dumps(ANCHORS)),
            ],
        )
        dst.execute(
            "CREATE TABLE experiment_profiles "
            "(split TEXT NOT NULL, household_id INTEGER NOT NULL, date TEXT NOT NULL, "
            "PRIMARY KEY(split, household_id, date))"
        )
        pairs = []
        for split, frame in (("train", train_profiles), ("test", test_profiles)):
            pairs.extend(
                (split, int(hid), str(day))
                for hid, day in frame[["household_id", "date"]]
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
        dst.executemany("INSERT INTO experiment_profiles VALUES (?,?,?)", pairs)
        dst.commit()
    finally:
        src.close()
        dst.close()


def run(overwrite_db: bool = False) -> Path:
    train, test = _prepare_official_splits(_load_parquets("train"), _load_parquets("test"))
    _create_experiment_db(train, test, overwrite_db)
    features = _feature_columns(train)
    test_features = _feature_columns(test)
    if features != test_features:
        raise ValueError("Training/test feature columns do not match")

    train_ids = sorted(train["household_id"].astype(int).unique().tolist())
    test_ids = sorted(test["household_id"].astype(int).unique().tolist())
    print(f"Official split: {len(train_ids)} train households, {len(test_ids)} test households")
    print(f"Test profiles: {test[['household_id','date']].drop_duplicates().shape[0]}")
    print(f"Personalized households: {test_ids}")

    # Global models use exactly the existing bigtest2 train-profile sample.
    global_single = _fit_single(train, features)
    global_bank = _fit_anchors(train, features)

    # Personalized models see all non-test days of each held-out household.
    intra_single: dict[int, XGBRegressor] = {}
    intra_banks: dict[int, dict[int, XGBRegressor]] = {}
    with sqlite3.connect(INTRA_DB) as conn:
        all_dates = _complete_dates(conn)
        test_pairs = set(
            (int(row.household_id), str(row.date))
            for row in test[["household_id", "date"]].drop_duplicates().itertuples()
        )
        for household_id in test_ids:
            rows = [
                profile
                for profile in (
                    _feature_day(conn, str(household_id), day)
                for day in all_dates
                if (household_id, day) not in test_pairs
                )
                if profile is not None
            ]
            if not rows:
                raise ValueError(f"No intra-household training profiles for {household_id}")
            personal = pd.concat(rows, ignore_index=True)
            intra_single[household_id] = _fit_single(personal, features)
            intra_banks[household_id] = _fit_anchors(personal, features)
            print(
                f"Household {household_id}: trained on "
                f"{personal[['household_id','date']].drop_duplicates().shape[0]} days"
            )

    # Existing globally trained models are kept as a no-weekday reference.
    legacy_single = XGBRegressor()
    legacy_single.load_model(LEGACY_SINGLE)
    legacy_bank: dict[int, XGBRegressor] = {}
    for offset in ANCHORS:
        model_path = LEGACY_ANCHORS / f"single_y{offset}.json"
        if model_path.is_file():
            model = XGBRegressor()
            model.load_model(model_path)
            legacy_bank[offset] = model

    if not legacy_bank:
        print("No legacy anchored model bank found; legacy single-step remains available.")

    grouped = {
        (int(hid), str(day)): profile.sort_values("timestep")
        for (hid, day), profile in test.groupby(["household_id", "date"], sort=True)
    }
    errors: list[dict[str, Any]] = []
    per_horizon: list[dict[str, Any]] = []
    direct_errors: list[dict[str, Any]] = []

    for (household_id, day), profile in grouped.items():
        values = profile["base_load"].astype(float).to_numpy()
        weekday = date.fromisoformat(day).weekday()
        truth = values
        methods: dict[str, list[float]] = {
            "legacy_global_single": _rollout_single(legacy_single, values, weekday, features),
            "global_weekday_single": _rollout_single(global_single, values, weekday, features),
            "intra_weekday_single": _rollout_single(intra_single[household_id], values, weekday, features),
        }
        if legacy_bank:
            methods["legacy_global_anchored_linear"] = _rollout_anchored(
                legacy_bank, values, day, "linear"
            )
            methods["legacy_global_anchored_recursive"] = _rollout_anchored(
                legacy_bank, values, day, "anchored_recursive"
            )
        methods["global_weekday_anchored_linear"] = _rollout_anchored(
            global_bank, values, day, "linear"
        )
        methods["global_weekday_anchored_recursive"] = _rollout_anchored(
            global_bank, values, day, "anchored_recursive"
        )
        methods["intra_weekday_anchored_linear"] = _rollout_anchored(
            intra_banks[household_id], values, day, "linear"
        )
        methods["intra_weekday_anchored_recursive"] = _rollout_anchored(
            intra_banks[household_id], values, day, "anchored_recursive"
        )

        for method, prediction in methods.items():
            prediction_array = np.asarray(prediction, dtype=float)
            errors.append(
                {
                    "household_id": household_id,
                    "date": day,
                    "method": method,
                    "rollout_rmse": _rmse(truth[1:], prediction_array[1:]),
                    "one_step_rmse": float("nan"),
                }
            )
            for horizon in range(1, PERIODS):
                per_horizon.append(
                    {
                        "household_id": household_id,
                        "date": day,
                        "method": method,
                        "horizon": horizon,
                        "rmse_squared": float((truth[horizon] - prediction_array[horizon]) ** 2),
                    }
                )

        # Exact next-step score over all rows in the held-out profiles.
        profile_rows = profile.loc[profile["next_value"].ne(-1)]
        for name, model in (
            ("global_weekday_single", global_single),
            ("intra_weekday_single", intra_single[household_id]),
        ):
            pred = model.predict(profile_rows[features])
            direct_errors.append(
                {
                    "household_id": household_id,
                    "date": day,
                    "method": name,
                    "one_step_rmse": _rmse(
                        profile_rows["next_value"].to_numpy(dtype=float),
                        np.asarray(pred, dtype=float),
                    ),
                }
            )

    out = EXPERIMENT_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    raw_path = out / f"intra_load_{stamp}_profile_metrics.csv"
    curves_path = out / f"intra_load_{stamp}_horizon_curves.csv"
    direct_path = out / f"intra_load_{stamp}_one_step_metrics.csv"
    summary_path = out / f"intra_load_{stamp}_summary.csv"
    pd.DataFrame(errors).to_csv(raw_path, index=False)
    curve_df = pd.DataFrame(per_horizon)
    curves = (
        curve_df.groupby(["method", "horizon"], as_index=False)["rmse_squared"]
        .mean()
        .assign(rmse=lambda df: np.sqrt(df["rmse_squared"]))
        .drop(columns="rmse_squared")
    )
    curves.to_csv(curves_path, index=False)
    direct_df = pd.DataFrame(direct_errors)
    direct_df.to_csv(direct_path, index=False)
    summary = (
        pd.DataFrame(errors)
        .groupby("method", as_index=False)
        .agg(mean_profile_rollout_rmse=("rollout_rmse", "mean"),
             median_profile_rollout_rmse=("rollout_rmse", "median"),
             profiles=("date", "count"))
    )
    direct_summary = direct_df.groupby("method", as_index=False)["one_step_rmse"].mean()
    summary = summary.merge(direct_summary, on="method", how="left")
    summary.to_csv(summary_path, index=False)
    manifest = {
        "seed": SEED,
        "anchors": ANCHORS,
        "selected_households": test_ids,
        "test_profiles": len(grouped),
        "train_profiles_global": int(train[["household_id", "date"]].drop_duplicates().shape[0]),
        "test_split_source": str((FEATURE_DIR / "test").relative_to(ROOT)),
        "database": str(INTRA_DB.relative_to(ROOT)),
        "feature_additions": ["day_of_week (Monday=0)", "is_weekend"],
        "personalized_training_policy": "all complete days for the held-out household except its exact official test profiles",
        "limitations": [
            "The existing profile-level split is retained; personal training may include dates later than a held-out day.",
            "RMSE is evaluated on the five official test households, not the 250 runtime constructs.",
            "Net cost is intentionally not run in this first RMSE-focused experiment.",
        ],
        "outputs": [str(p.relative_to(ROOT)) for p in (raw_path, curves_path, direct_path, summary_path)],
    }
    manifest_path = out / f"intra_load_{stamp}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved summary: {summary_path.relative_to(ROOT)}")
    print(f"Saved horizon curves: {curves_path.relative_to(ROOT)}")
    print(summary.to_string(index=False))
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite-db",
        action="store_true",
        help="Replace only this experiment's source_runtime_intra_load.db database.",
    )
    args = parser.parse_args()
    run(overwrite_db=args.overwrite_db)


if __name__ == "__main__":
    main()
