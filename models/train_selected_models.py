import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.simulation.controllers.mpc.predictors.ml.shared_helpers._base_load import (
    _build_base_load_features,
)
from training.tuning import pred_hypam_sweep
from training.tuning import pv_ev_hypam_sweep


ROOT_DIR = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT_DIR / "training" / "features" / "feature_parquets"
TUNING_ROOT = ROOT_DIR / "training" / "tuning"
MODEL_ROOT = ROOT_DIR / "models"
LOAD_DIRECT_HORIZONS = (2, 4, 8, 16, 32, 64, 80)
PV_DIRECT_HORIZONS = (2, 4, 8, 16, 32, 64)
SPLITS_TO_FIT = ("train", "validation")
IDENTIFIER_COLUMNS = {
    "profile_id",
    "household_id",
    "date",
    "ev_key",
    "phase",
    "next_state",
    "next_value",
    "time_at_station",
}
TARGET_PATTERN = re.compile(r"(?:y|station_y)\d+")
BASE_PARAMS: dict[str, Any] = {"random_state": 42, "n_jobs": -1}
Dataset = Literal["load", "pv", "ev", "ev_station"]


def _read_load_split(split: str) -> pd.DataFrame:
    split_dir = FEATURE_ROOT / "load" / "lateral" / split
    files = sorted(split_dir.glob("ch_load_features_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No load feature Parquets found in {split_dir}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _load_feature_columns(frame: pd.DataFrame) -> list[str]:
    return pred_hypam_sweep._get_feature_columns(frame)


def _rebuild_load_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    split: str,
) -> pd.DataFrame:
    required = {"profile_id", "timestep", "date", "base_load"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{split} load data is missing columns: {missing}")
    rebuilt = frame.copy()
    for profile_id, profile in frame.groupby("profile_id", sort=False):
        profile = profile.sort_values("timestep")
        timesteps = profile["timestep"].tolist()
        if timesteps != list(range(1, 97)):
            raise ValueError(
                f"Expected load profile {profile_id} in {split} data to have "
                "exactly timesteps 1-96"
            )
        values = profile["base_load"].to_numpy(dtype=float)
        if pd.isna(values).any():
            raise ValueError(f"Load profile {profile_id} in {split} has missing values")
        rows = []
        for index, value in enumerate(values):
            features = _build_base_load_features(
                current_timestep=index + 1,
                current_base_load=float(value),
                base_load_history=values[:index].tolist(),
                required_features=feature_columns,
                profile_date=str(profile["date"].iloc[0]),
            )
            missing_features = set(feature_columns) - set(features)
            if missing_features:
                raise ValueError(
                    f"Runtime load feature builder omitted {sorted(missing_features)}"
                )
            rows.append({column: features[column] for column in feature_columns})
        rebuilt.loc[profile.index, feature_columns] = pd.DataFrame(
            rows,
            index=profile.index,
        )
    if rebuilt[feature_columns].isna().any().any():
        raise ValueError(f"Rebuilt {split} load features contain missing values")
    return rebuilt


def _read_and_rebuild(
    dataset: Dataset,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    for split in SPLITS_TO_FIT:
        if dataset == "load":
            raw = _read_load_split(split)
            columns = _load_feature_columns(raw) if feature_columns is None else feature_columns
            frames.append(_rebuild_load_features(raw, columns, split))
        else:
            raw = pv_ev_hypam_sweep._read_split(dataset, split)
            columns = (
                pv_ev_hypam_sweep._get_feature_columns(raw, dataset)
                if feature_columns is None
                else feature_columns
            )
            frames.append(
                pv_ev_hypam_sweep._build_runtime_feature_frame(
                    dataset,
                    raw,
                    columns,
                    split,
                )
            )
    if feature_columns is None:
        raise RuntimeError(f"Feature columns were not resolved for {dataset}")
    return pd.concat(frames, ignore_index=True), feature_columns


def _read_best_params(dataset: Dataset, horizon: int | None) -> dict[str, Any]:
    if horizon is not None:
        best_path = (
            TUNING_ROOT / dataset / f"step_{horizon}" / "best_params.json"
        )
    else:
        tuning_target = "ev" if dataset == "ev_station" else dataset
        best_path = (
            TUNING_ROOT / tuning_target / "lateral" / "y1" / "best_params.json"
        )
    if not best_path.is_file():
        raise FileNotFoundError(
            f"Missing selected hyperparameters for {dataset}: {best_path}"
        )
    with best_path.open(encoding="utf-8") as file:
        result = json.load(file)
    params = result.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError(f"Invalid parameter selection in {best_path}")
    expected_params = {"n_estimators", "max_depth", "learning_rate"}
    if set(params) != expected_params:
        raise ValueError(
            f"Expected only {sorted(expected_params)} in {best_path}, "
            f"found {sorted(params)}"
        )
    if horizon is not None or int(params["n_estimators"]) != 100:
        grid_path = best_path.with_name("grid_results.csv")
        if not grid_path.is_file():
            raise FileNotFoundError(
                f"Cannot select the best 100-tree configuration without {grid_path}"
            )
        results = pd.read_csv(grid_path)
        candidates = results.loc[results["n_estimators"] == 100]
        if horizon is not None:
            score_column = "validation_direct_rmse"
        else:
            score_column = (
                "validation_rmse" if dataset == "pv" else "validation_macro_f1"
            )
        if candidates.empty or score_column not in candidates:
            raise ValueError(
                f"No 100-tree tuning results with '{score_column}' in {grid_path}"
            )
        best = candidates.sort_values(
            score_column,
            ascending=dataset == "pv",
        ).iloc[0]
        params = {
            "n_estimators": int(best["n_estimators"]),
            "max_depth": int(best["max_depth"]),
            "learning_rate": float(best["learning_rate"]),
        }
    return params


def _target_column(dataset: Dataset, horizon: int | None) -> str:
    if horizon is not None:
        supported_horizons = {
            "load": LOAD_DIRECT_HORIZONS,
            "pv": PV_DIRECT_HORIZONS,
        }.get(dataset, ())
        if horizon not in supported_horizons:
            raise ValueError(f"Unsupported direct target: {dataset} t+{horizon}")
        return f"y{horizon}"
    if dataset == "ev_station":
        return "station_y1"
    return "y1"


def _make_model(
    dataset: Dataset,
    params: dict[str, Any],
) -> XGBRegressor | XGBClassifier:
    if dataset in {"load", "pv"}:
        return XGBRegressor(
            **BASE_PARAMS,
            objective="reg:squarederror",
            **params,
        )
    if dataset == "ev_station":
        return XGBClassifier(
            **BASE_PARAMS,
            objective="binary:logistic",
            eval_metric="logloss",
            **params,
        )
    return XGBClassifier(
        **BASE_PARAMS,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        **params,
    )


def _fit_and_save(
    dataset: Dataset,
    frame: pd.DataFrame,
    feature_columns: list[str],
    horizon: int | None,
    params: dict[str, Any],
) -> Path:
    target_column = _target_column(dataset, horizon)
    if target_column not in frame.columns:
        raise ValueError(f"{dataset} training data is missing '{target_column}'")
    valid = frame[target_column].ne(-1)
    if dataset == "ev_station":
        if "work_day" not in frame.columns:
            raise ValueError("EV charging-station training data is missing 'work_day'")
        valid &= frame["work_day"].eq(1)
    selected = frame.loc[valid]
    if selected.empty:
        raise ValueError(f"No valid training rows for {dataset} {target_column}")
    inputs = selected[feature_columns]
    targets = selected[target_column]
    if inputs.isna().any().any() or targets.isna().any():
        raise ValueError(f"Missing values in {dataset} training data for {target_column}")
    if dataset == "ev_station" and set(targets.unique()) != {0, 1}:
        raise ValueError(
            "EV charging-station training data must contain both binary classes"
        )
    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(inputs[column])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric model features for {dataset}: {non_numeric}")

    model = _make_model(dataset, params)
    model.fit(inputs, targets)
    if horizon is None and dataset in {"load", "pv"}:
        output_paths = [
            MODEL_ROOT / dataset / "lateral" / "y1" / "model.json"
        ]
    elif horizon is None and dataset == "ev":
        output_paths = [
            MODEL_ROOT / "ev" / "lateral" / "y1" / "status.json"
        ]
    elif horizon is None:
        output_paths = [
            MODEL_ROOT / "ev" / "lateral" / "y1" / "charging_station.json"
        ]
    else:
        output_paths = [
            MODEL_ROOT
            / dataset
            / "per_horizon_single_step"
            / f"single_y{horizon}.json"
        ]
    for output_path in output_paths:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(output_path)
        print(
            f"Trained {dataset} {target_column} on {len(selected)} train+validation "
            f"rows ({len(feature_columns)} features), params={params}; "
            f"saved {output_path}"
        )
    return output_paths[0]


def train_selected_models(
    datasets: tuple[Dataset, ...] = ("load", "pv", "ev"),
    only_horizon: int | None = None,
    all_horizons: bool = False,
) -> None:
    """Fit selected lateral models on train+validation."""
    if all_horizons and only_horizon is not None:
        raise ValueError("--all-horizons cannot be combined with --horizon")
    if all_horizons and any(dataset not in {"load", "pv"} for dataset in datasets):
        raise ValueError("--all-horizons supports only --targets load and/or pv")
    if only_horizon is not None:
        if len(datasets) != 1 or datasets[0] not in {"load", "pv"}:
            raise ValueError("Training a direct horizon requires --targets load or pv")
        supported_horizons = (
            LOAD_DIRECT_HORIZONS if datasets[0] == "load" else PV_DIRECT_HORIZONS
        )
        if only_horizon not in supported_horizons:
            raise ValueError(
                f"Unsupported {datasets[0]} horizon {only_horizon}; "
                f"expected one of {supported_horizons}"
            )
    for dataset in datasets:
        raw_training = (
            _read_load_split("train")
            if dataset == "load"
            else pv_ev_hypam_sweep._read_split(dataset, "train")
        )
        feature_columns = (
            _load_feature_columns(raw_training)
            if dataset == "load"
            else pv_ev_hypam_sweep._get_feature_columns(raw_training, dataset)
        )
        training_frame, feature_columns = _read_and_rebuild(dataset, feature_columns)
        if all_horizons:
            horizons = (
                LOAD_DIRECT_HORIZONS
                if dataset == "load"
                else PV_DIRECT_HORIZONS
            )
        elif only_horizon is not None:
            horizons: tuple[int | None, ...] = (only_horizon,)
        else:
            horizons = (None,)
        for horizon in horizons:
            params = _read_best_params(dataset, horizon)
            _fit_and_save(
                dataset,
                training_frame,
                feature_columns,
                horizon,
                params,
            )
        if dataset == "ev":
            station_training, station_features = _read_and_rebuild(
                "ev_station",
                pv_ev_hypam_sweep._get_feature_columns(raw_training, "ev_station"),
            )
            station_params = _read_best_params("ev_station", None)
            _fit_and_save(
                "ev_station",
                station_training,
                station_features,
                None,
                station_params,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Retrain selected single-step and direct-anchor models using "
            "train+validation data."
        )
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("load", "pv", "ev", "ev_station"),
        default=["load", "pv", "ev"],
        help="Targets to train (default: load, PV, and pooled EV models).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        help="Train one direct load/PV horizon; use with --targets load or pv.",
    )
    parser.add_argument(
        "--all-horizons",
        action="store_true",
        help="Train all configured direct horizons for load and/or PV.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=LOAD_DIRECT_HORIZONS,
        help="Train only this direct load horizon; use together with --targets load.",
    )
    args = parser.parse_args()
    train_selected_models(
        tuple(args.targets),
        only_horizon=args.horizon,
        all_horizons=args.all_horizons,
    )


if __name__ == "__main__":
    main()
