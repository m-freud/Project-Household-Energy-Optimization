from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from models import train_selected_models as lateral_trainer
from training.features.feature_parquets._longitudinal import (
    entity_output_dir,
    read_training_profiles,
)
from training.tuning import pv_ev_hypam_sweep


ROOT_DIR = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT_DIR / "training" / "features" / "feature_parquets"
TRAINING_DATABASE = ROOT_DIR / "sqlite" / "source_runtime_training.db"
MODEL_ROOT = ROOT_DIR / "models"
LOAD_FEATURE_PATTERN = "ch_load_features*.parquet"
EV_FEATURE_PATTERN = "ev_status_features*.parquet"


def _read_entity_features(target: str, entity_id: str, dates: list[str]) -> pd.DataFrame:
    if target == "load":
        feature_root = FEATURE_ROOT / "load" / "longitudinal"
        pattern = LOAD_FEATURE_PATTERN
    elif target == "ev":
        feature_root = FEATURE_ROOT / "ev" / "longitudinal"
        pattern = EV_FEATURE_PATTERN
    else:
        raise ValueError(f"Unsupported longitudinal target: {target}")

    feature_dir = entity_output_dir(feature_root, entity_id)
    paths = sorted(feature_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"No {target} feature Parquets for entity {entity_id} in {feature_dir}"
        )
    frame = pd.concat(
        [pd.read_parquet(path) for path in paths],
        ignore_index=True,
    )
    required = {"profile_id", "date", "timestep"}
    id_column = "household_id" if target == "load" else "veh_id"
    required.add(id_column)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"{target} features for {entity_id} are missing columns: {missing}"
        )
    expected_dates = set(dates)
    actual_dates = set(frame["date"].astype(str))
    if actual_dates != expected_dates:
        raise ValueError(
            f"{target} feature dates for {entity_id} differ from manifest; "
            f"missing={sorted(expected_dates - actual_dates)[:5]}, "
            f"unexpected={sorted(actual_dates - expected_dates)[:5]}"
        )
    expected_id = int(entity_id) if target == "load" else entity_id
    if set(frame[id_column].unique()) != {expected_id}:
        raise ValueError(f"{target} Parquets contain the wrong entity ID for {entity_id}")
    rows_per_profile = frame.groupby("profile_id")["timestep"].agg(
        row_count="size",
        unique_timesteps="nunique",
        minimum="min",
        maximum="max",
    )
    invalid_profiles = rows_per_profile.loc[
        (rows_per_profile["row_count"] != 96)
        | (rows_per_profile["unique_timesteps"] != 96)
        | (rows_per_profile["minimum"] != 1)
        | (rows_per_profile["maximum"] != 96)
    ]
    if not invalid_profiles.empty:
        raise ValueError(
            f"{target} features for {entity_id} contain invalid profiles: "
            f"{invalid_profiles.index.tolist()[:5]}"
        )
    return frame


def _fit_and_save(
    model: XGBRegressor | XGBClassifier,
    features: pd.DataFrame,
    targets: pd.Series,
    output_path: Path,
    *,
    model_name: str,
    class_labels: list[int] | None = None,
) -> None:
    if features.empty:
        raise ValueError(f"No valid training rows for {model_name}")
    if features.isna().any().any() or targets.isna().any():
        raise ValueError(f"Missing values in training data for {model_name}")
    fit_targets = targets
    if class_labels is not None:
        label_to_index = {label: index for index, label in enumerate(class_labels)}
        fit_targets = targets.astype(int).map(label_to_index)
        if fit_targets.isna().any():
            raise ValueError(
                f"Training targets for {model_name} contain labels outside {class_labels}"
            )
        fit_targets = fit_targets.astype(int)
    model.fit(features, fit_targets)
    tree_count = model.get_booster().num_boosted_rounds()
    if tree_count != 100:
        raise RuntimeError(f"{model_name} has {tree_count} trees, expected 100")
    if class_labels is not None:
        model.get_booster().set_attr(ev_status_classes=json.dumps(class_labels))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(output_path)
    print(
        f"Trained {model_name}: {len(features)} rows, {len(features.columns)} "
        f"features, 100 trees -> {output_path}"
    )


def _make_status_model(
    labels: list[int],
    params: dict[str, int | float],
) -> XGBClassifier:
    unique_labels = sorted({int(label) for label in labels})
    if len(unique_labels) < 2 or not set(unique_labels).issubset({0, 1, 2, 3}):
        raise ValueError(
            "EV status labels must contain at least two valid states in 0..3; "
            f"found {labels}"
        )
    if len(unique_labels) == 2:
        return XGBClassifier(
            **lateral_trainer.BASE_PARAMS,
            objective="binary:logistic",
            eval_metric="logloss",
            **params,
        )
    return XGBClassifier(
        **lateral_trainer.BASE_PARAMS,
        objective="multi:softprob",
        num_class=len(unique_labels),
        eval_metric="mlogloss",
        **params,
    )


def _train_load_entity(entity_id: str, dates: list[str]) -> int:
    frame = _read_entity_features("load", entity_id, dates)
    feature_columns = lateral_trainer._load_feature_columns(frame)
    entity_name = entity_output_dir(
        FEATURE_ROOT / "load" / "longitudinal",
        entity_id,
    ).parent.name
    model_dir = MODEL_ROOT / "load" / "longitudinal" / entity_name
    model_count = 0

    targets = (None, *lateral_trainer.LOAD_DIRECT_HORIZONS)
    for horizon in targets:
        target_column = "y1" if horizon is None else f"y{horizon}"
        if target_column not in frame:
            raise ValueError(
                f"Load features for {entity_id} are missing {target_column}"
            )
        valid = frame[target_column].ne(-1)
        selected = frame.loc[valid]
        params = lateral_trainer._read_best_params("load", horizon)
        model = XGBRegressor(
            **lateral_trainer.BASE_PARAMS,
            objective="reg:squarederror",
            **params,
        )
        if horizon is None:
            output_path = model_dir / "y1" / "model.json"
        else:
            output_path = (
                model_dir
                / "per_horizon_single_step"
                / f"single_y{horizon}.json"
            )
        _fit_and_save(
            model,
            selected[feature_columns],
            selected[target_column],
            output_path,
            model_name=f"Load {entity_id} {target_column}",
        )
        model_count += 1
    return model_count


def _train_ev_entity(
    entity_id: str,
    dates: list[str],
    runtime_work_days: dict[str, bool],
) -> int:
    frame = _read_entity_features("ev", entity_id, dates)
    feature_columns = pv_ev_hypam_sweep._get_feature_columns(frame, "ev")
    entity_name = entity_output_dir(
        FEATURE_ROOT / "ev" / "longitudinal",
        entity_id,
    ).parent.name
    model_dir = MODEL_ROOT / "ev" / "longitudinal" / entity_name / "y1"
    status_rows = frame["y1"].ne(-1)
    status_training = frame.loc[status_rows]
    status_labels = sorted(status_training["y1"].astype(int).unique().tolist())
    if any(runtime_work_days.values()) and 3 not in status_labels:
        raise ValueError(
            f"EV {entity_id} has runtime work-days but no charging-station "
            "state-3 training rows"
        )
    status_params = lateral_trainer._read_best_params("ev", None)
    status_model = _make_status_model(status_labels, status_params)
    _fit_and_save(
        status_model,
        status_training[feature_columns],
        status_training["y1"],
        model_dir / "status.json",
        model_name=f"EV {entity_id} status y1 (classes={status_labels})",
        class_labels=status_labels,
    )
    return 1


def train_longitudinal_models(targets: tuple[str, ...] = ("load", "ev")) -> None:
    unknown_targets = set(targets) - {"load", "ev"}
    if unknown_targets:
        raise ValueError(f"Unsupported longitudinal targets: {sorted(unknown_targets)}")
    if not TRAINING_DATABASE.is_file():
        raise FileNotFoundError(f"Training database not found: {TRAINING_DATABASE}")

    with sqlite3.connect(TRAINING_DATABASE) as connection:
        load_profiles = (
            read_training_profiles(connection, "load") if "load" in targets else {}
        )
        ev_profiles = (
            read_training_profiles(connection, "ev_status") if "ev" in targets else {}
        )
        runtime_work_days: dict[str, dict[str, bool]] = {}
        if "ev" in targets:
            for entity_id, profile_date, work_day in connection.execute(
                """
                SELECT entity_id, profile_date, work_day
                FROM longitudinal_profile_manifest
                WHERE target = 'ev_status' AND split = 'runtime'
                ORDER BY entity_id, profile_date
                """
            ):
                runtime_work_days.setdefault(str(entity_id), {})[
                    str(profile_date)
                ] = bool(work_day)

    trained_models = 0
    for entity_id, dates in load_profiles.items():
        trained_models += _train_load_entity(entity_id, dates)
    for entity_id, dates in ev_profiles.items():
        trained_models += _train_ev_entity(
            entity_id,
            dates,
            runtime_work_days.get(entity_id, {}),
        )
    print(f"Trained {trained_models} longitudinal models.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one longitudinal model set per manifest entity."
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("load", "ev"),
        default=["load", "ev"],
        help="Longitudinal datasets to train (default: load and EV).",
    )
    args = parser.parse_args()
    train_longitudinal_models(tuple(args.targets))


if __name__ == "__main__":
    main()
