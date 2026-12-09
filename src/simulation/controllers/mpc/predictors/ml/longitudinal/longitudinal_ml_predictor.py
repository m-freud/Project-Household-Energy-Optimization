from __future__ import annotations

import json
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
)
from src.simulation.controllers.mpc.predictors.ml.shared_helpers._ev_status import (
    _build_ev_channel_neutral_features,
)
from src.simulation.household import Household


LOAD_ANCHOR_HORIZONS = (1, 2, 4, 8, 16, 32, 64, 80)
TModel = TypeVar("TModel", XGBRegressor, XGBClassifier)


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
    ) -> XGBClassifier:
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
            self._ev_status_models_by_vehicle[vehicle_id] = status_model
        return self._ev_status_models_by_vehicle[vehicle_id]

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

    @staticmethod
    def _decode_predicted_status(
        status_model: XGBClassifier,
        predicted_value: int,
    ) -> int:
        booster = (
            status_model.get_booster()
            if hasattr(status_model, "get_booster")
            else None
        )
        raw_classes = (
            booster.attr("ev_status_classes") if booster is not None else None
        )
        if raw_classes is None:
            return int(predicted_value)
        classes = [int(value) for value in json.loads(raw_classes)]
        if predicted_value < 0 or predicted_value >= len(classes):
            raise ValueError(
                f"Longitudinal EV model predicted out-of-range class index "
                f"{predicted_value} for classes {classes}"
            )
        return classes[predicted_value]

    def _predict_ev(
        self,
        household: Household,
        ev_key: str,
        horizon: int,
    ) -> tuple[list[int], list[int], list[int]]:
        ev = getattr(household, ev_key)
        if ev is None:
            empty = [0] * horizon
            return empty, empty.copy(), empty.copy()
        if horizon <= 0:
            return [], [], []

        vehicle_id = self._require_entity_id(
            getattr(household, f"{ev_key}_veh_id"),
            f"{ev_key} runtime profile",
        )
        profile_date = getattr(household, f"{ev_key}_profile_date")
        work_day = getattr(household, f"{ev_key}_work_day")
        if profile_date is None or work_day is None:
            raise ValueError(f"Missing runtime profile metadata for {ev_key}")

        status_model = self._load_ev_models(vehicle_id)
        status_features = get_model_feature_names(status_model, STATUS_FEATURES)
        current_status = int(ev.status)
        current_station = int(ev.at_charging_station)
        if current_status not in (0, 1, 2, 3):
            raise ValueError(f"{ev_key} has invalid current status {current_status}")
        if bool(ev.at_home) != (current_status == 0):
            raise ValueError(f"{ev_key} home flag does not match status {current_status}")
        if bool(current_station) != (current_status == 3):
            raise ValueError(
                f"{ev_key} charging-station flag does not match status {current_status}"
            )

        current_timestep = int(household.current_timestep)
        status_history = [
            int(value)
            for step, value in sorted(
                household.history.get(f"{ev_key}_status", {}).items()
            )
            if step < current_timestep
        ]
        status_predictions = [current_status]
        home_predictions = [int(current_status == 0)]
        station_predictions = [current_station]

        for _ in range(horizon - 1):
            feature_data = {
                "timestep": current_timestep,
                "status": current_status,
                "status_history": status_history,
                "profile_date": str(profile_date),
                "work_day": bool(work_day),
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
            predicted_value = int(
                status_model.predict(
                    pd.DataFrame([status_row], columns=status_features)
                )[0]
            )
            next_status = self._decode_predicted_status(
                status_model,
                predicted_value,
            )
            if next_status not in (0, 1, 2, 3):
                raise ValueError(
                    f"Longitudinal EV model predicted invalid status {next_status}"
                )

            next_station = int(next_status == 3)

            status_history.append(current_status)
            current_status = next_status
            current_station = next_station
            current_timestep += 1
            status_predictions.append(current_status)
            home_predictions.append(int(current_status == 0))
            station_predictions.append(current_station)

        return status_predictions, home_predictions, station_predictions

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
            status, home, station = self._predict_ev(household, key, horizon)
            results[f"{key}_status"] = status
            results[f"{key}_at_home"] = home
            results[f"{key}_at_charging_station"] = station

        if ev_key is not None:
            return results
        return {
            "ev1_status": results.get("ev1_status", [0] * horizon),
            "ev1_at_home": results.get("ev1_at_home", [0] * horizon),
            "ev1_at_charging_station": results.get(
                "ev1_at_charging_station",
                [0] * horizon,
            ),
            "ev2_status": results.get("ev2_status", [0] * horizon),
            "ev2_at_home": results.get("ev2_at_home", [0] * horizon),
            "ev2_at_charging_station": results.get(
                "ev2_at_charging_station",
                [0] * horizon,
            ),
        }
