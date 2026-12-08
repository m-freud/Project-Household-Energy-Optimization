from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import quote

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.simulation.controllers.mpc.predictors.ml.anchored.anchored_ml_predictor import (
    AnchoredMLPredictor,
)
from src.simulation.controllers.mpc.predictors.ml.anchored.helpers.base_load import (
    predict_base_load,
)
from src.simulation.controllers.mpc.predictors.ml.model_interface import (
    get_model_feature_names,
)
from src.simulation.controllers.mpc.predictors.ml.single_step.helpers.pooled_ev_status import (
    STATUS_FEATURES,
    STATION_FEATURES,
)
from src.simulation.controllers.mpc.predictors.ml.shared_helpers._ev_status import (
    _to_legacy_ev_classifier_status,
    _build_ev_channel_neutral_features,
    _build_ev_station_features,
)
from src.simulation.household import Household


LOAD_ANCHOR_HORIZONS = (1, 2, 4, 8, 16, 32, 64, 80)
TModel = TypeVar("TModel", XGBRegressor, XGBClassifier)


def validate_longitudinal_station_model_coverage(
    model_root: Path,
    source_runtime_database: Path,
) -> None:
    if not source_runtime_database.is_file():
        raise FileNotFoundError(
            f"Missing runtime profile database: {source_runtime_database}"
        )

    connection = sqlite3.connect(source_runtime_database)
    try:
        runtime_work_days = list(
            connection.execute(
                """
                SELECT veh_id, MAX(work_day)
                FROM psrc_runtime_profiles
                GROUP BY veh_id
                ORDER BY veh_id
                """
            )
        )
    finally:
        connection.close()

    if not runtime_work_days:
        raise ValueError("No EV runtime profile assignments found")

    missing_station_models = [
        str(vehicle_id)
        for vehicle_id, has_work_day in runtime_work_days
        if has_work_day
        and not (
            Path(model_root)
            / "ev"
            / "longitudinal"
            / f"entity-{quote(str(vehicle_id), safe='')}"
            / "y1"
            / "charging_station.json"
        ).is_file()
    ]
    if missing_station_models:
        raise FileNotFoundError(
            "Missing charging-station models for EVs with runtime workdays: "
            f"{missing_station_models}"
        )


class LongitudinalMLPredictor(AnchoredMLPredictor[XGBRegressor, XGBClassifier]):
    def __init__(
        self,
        *,
        model_root: Path,
        pv_gen_model_bank: dict[int, XGBRegressor],
        prediction_mode: Literal["single_step", "multi_model"] = "multi_model",
        interpolation: str | None = None,
    ) -> None:
        if prediction_mode not in {"single_step", "multi_model"}:
            raise ValueError(f"Unknown longitudinal prediction mode: {prediction_mode}")
        if interpolation is None:
            interpolation = (
                "recursive" if prediction_mode == "single_step" else "linear"
            )
        super().__init__(
            base_load_model_bank={},
            pv_gen_model_bank=pv_gen_model_bank,
            ev1_model_bank={},
            ev2_model_bank={},
            base_load_interpolation=interpolation,
            pv_gen_interpolation=interpolation,
        )
        self.model_root = Path(model_root)
        self.prediction_mode = prediction_mode
        self._load_banks_by_entity: dict[str, dict[int, XGBRegressor]] = {}
        self._ev_status_models_by_vehicle: dict[str, XGBClassifier] = {}
        self._ev_station_models_by_vehicle: dict[str, XGBClassifier | None] = {}

    @staticmethod
    def _entity_directory(entity_id: str) -> str:
        return f"entity-{quote(entity_id, safe='')}"

    @staticmethod
    def _require_entity_id(entity_id: str | None, context: str) -> str:
        if entity_id is None or not str(entity_id).strip():
            raise ValueError(f"Missing longitudinal model entity ID for {context}")
        return str(entity_id)

    @staticmethod
    def _load_model(
        model_path: Path,
        model_class: type[TModel],
    ) -> TModel:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing longitudinal model: {model_path}")
        model = model_class()
        try:
            model.load_model(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load longitudinal model from '{model_path}'."
            ) from exc
        return model

    def _load_load_bank(self, source_household_id: str) -> dict[int, XGBRegressor]:
        if source_household_id not in self._load_banks_by_entity:
            entity_dir = (
                self.model_root
                / "load"
                / "longitudinal"
                / self._entity_directory(source_household_id)
            )
            model_paths = {1: entity_dir / "y1" / "model.json"}
            if self.prediction_mode == "multi_model":
                model_paths.update(
                    {
                        horizon: entity_dir
                        / "per_horizon_single_step"
                        / f"single_y{horizon}.json"
                        for horizon in LOAD_ANCHOR_HORIZONS
                        if horizon != 1
                    }
                )
            self._load_banks_by_entity[source_household_id] = {
                horizon: self._load_model(path, XGBRegressor)
                for horizon, path in model_paths.items()
            }
        return self._load_banks_by_entity[source_household_id]

    def _load_ev_models(
        self,
        vehicle_id: str,
    ) -> tuple[XGBClassifier, XGBClassifier | None]:
        if vehicle_id not in self._ev_status_models_by_vehicle:
            entity_dir = (
                self.model_root
                / "ev"
                / "longitudinal"
                / self._entity_directory(vehicle_id)
                / "y1"
            )
            status_model = self._load_model(
                entity_dir / "status.json",
                XGBClassifier,
            )
            station_path = entity_dir / "charging_station.json"
            station_model = (
                self._load_model(station_path, XGBClassifier)
                if station_path.is_file()
                else None
            )
            self._ev_status_models_by_vehicle[vehicle_id] = status_model
            self._ev_station_models_by_vehicle[vehicle_id] = station_model
        return (
            self._ev_status_models_by_vehicle[vehicle_id],
            self._ev_station_models_by_vehicle[vehicle_id],
        )

    def predict_base_load(
        self,
        household: Household,
        horizon: int,
    ) -> dict[str, list[float]]:
        source_household_id = self._require_entity_id(
            household.base_load_source_household_id,
            f"runtime household {household.household_id} load",
        )
        return predict_base_load(
            model_bank=self._load_load_bank(source_household_id),
            household=household,
            horizon=horizon,
            interpolation=self.base_load_interpolation,
        )

    def _predict_ev(
        self,
        household: Household,
        ev_key: str,
        horizon: int,
    ) -> tuple[list[int], list[int]]:
        ev = getattr(household, ev_key)
        if ev is None:
            return [0] * horizon, [0] * horizon
        if horizon <= 0:
            return [], []

        vehicle_id = self._require_entity_id(
            getattr(household, f"{ev_key}_veh_id"),
            f"{ev_key} runtime profile",
        )
        profile_date = getattr(household, f"{ev_key}_profile_date")
        work_day = getattr(household, f"{ev_key}_work_day")
        if profile_date is None or work_day is None:
            raise ValueError(f"Missing runtime profile metadata for {ev_key}")

        status_model, station_model = self._load_ev_models(vehicle_id)
        status_features = get_model_feature_names(status_model, STATUS_FEATURES)
        station_features = (
            get_model_feature_names(station_model, STATION_FEATURES)
            if station_model is not None
            else []
        )
        current_status = _to_legacy_ev_classifier_status(int(ev.status))
        current_station = int(ev.at_charging_station)
        if current_status not in (0, 1, 2):
            raise ValueError(f"{ev_key} has invalid current status {current_status}")
        if bool(ev.at_home) != (current_status == 0):
            raise ValueError(f"{ev_key} home flag does not match status {current_status}")
        if current_station and current_status != 2:
            raise ValueError(f"{ev_key} is at a charging station while not parked")

        current_timestep = int(household.current_timestep)
        status_history = [
            _to_legacy_ev_classifier_status(int(value))
            for step, value in sorted(
                household.history.get(f"{ev_key}_status", {}).items()
            )
            if step < current_timestep
        ]
        station_history = [
            int(value)
            for step, value in sorted(
                household.history.get(f"{ev_key}_at_charging_station", {}).items()
            )
            if step < current_timestep
        ]
        home_predictions = [int(current_status == 0)]
        station_predictions = [current_station]

        for _ in range(horizon - 1):
            feature_data = {
                "timestep": current_timestep,
                "status": current_status,
                "status_history": status_history,
                "profile_date": str(profile_date),
                "work_day": bool(work_day),
                "at_charging_station": current_station,
                "station_history": station_history,
            }
            status_row = _build_ev_channel_neutral_features(
                feature_data,
                required_features=status_features,
            )
            missing_status = set(status_features) - status_row.keys()
            if missing_status:
                raise ValueError(
                    f"Missing longitudinal EV status features: "
                    f"{sorted(missing_status)}"
                )
            next_status = int(
                status_model.predict(
                    pd.DataFrame([status_row], columns=status_features)
                )[0]
            )
            if next_status not in (0, 1, 2):
                raise ValueError(
                    f"Longitudinal EV model predicted invalid status {next_status}"
                )

            next_station = 0
            if work_day and next_status == 2:
                if station_model is None:
                    raise RuntimeError(
                        f"EV {vehicle_id} has a runtime work-day but no "
                        "charging-station model"
                    )
                station_row = _build_ev_station_features(
                    feature_data,
                    required_features=station_features,
                )
                missing_station = set(station_features) - station_row.keys()
                if missing_station:
                    raise ValueError(
                        f"Missing longitudinal charging-station features: "
                        f"{sorted(missing_station)}"
                    )
                next_station = int(
                    station_model.predict(
                        pd.DataFrame([station_row], columns=station_features)
                    )[0]
                )
                if next_station not in (0, 1):
                    raise ValueError(
                        f"Longitudinal station model predicted invalid class "
                        f"{next_station}"
                    )

            status_history.append(current_status)
            station_history.append(current_station)
            current_status = next_status
            current_station = next_station
            current_timestep += 1
            home_predictions.append(int(current_status == 0))
            station_predictions.append(current_station)

        return home_predictions, station_predictions

    def predict_ev_status(
        self,
        household: Household,
        horizon: int,
        ev_key: str | None = None,
    ) -> dict[str, list[int]]:
        if ev_key not in (None, "ev1", "ev2"):
            raise ValueError("wrong ev_key, expected ev1 or ev2")

        results: dict[str, list[int]] = {}
        for key in ("ev1", "ev2"):
            if ev_key is not None and key != ev_key:
                continue
            home, station = self._predict_ev(household, key, horizon)
            results[f"{key}_at_home"] = home
            results[f"{key}_at_charging_station"] = station

        if ev_key is not None:
            return results
        return {
            "ev1_at_home": results.get("ev1_at_home", [0] * horizon),
            "ev1_at_charging_station": results.get(
                "ev1_at_charging_station",
                [0] * horizon,
            ),
            "ev2_at_home": results.get("ev2_at_home", [0] * horizon),
            "ev2_at_charging_station": results.get(
                "ev2_at_charging_station",
                [0] * horizon,
            ),
        }
