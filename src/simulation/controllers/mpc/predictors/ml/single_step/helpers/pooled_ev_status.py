import pandas as pd

from src.simulation.controllers.mpc.predictors.ml.model_interface import (
    TClassifier,
    get_model_feature_names,
)
from src.simulation.controllers.mpc.predictors.ml.shared_helpers._ev_status import (
    _build_ev_channel_neutral_features,
    _build_ev_station_features,
    _to_legacy_ev_classifier_status,
)
from src.simulation.household import Household


STATUS_FEATURES = [
    "timestep",
    "status",
    "time_sin",
    "time_cos",
    "steps_in_current_state",
    "phase_id",
    *(f"status_lag_{lag}" for lag in (1, 2, 4, 8)),
    *(f"status_lag_{lag}_is_pad" for lag in (1, 2, 4, 8)),
    *(f"weekday_{day}" for day in range(7)),
    *(f"month_{month}" for month in range(1, 13)),
    "work_day",
]
STATION_FEATURES = [
    *STATUS_FEATURES,
    "at_charging_station",
    *(f"station_lag_{lag}" for lag in (1, 2, 4, 8)),
    *(f"station_lag_{lag}_is_pad" for lag in (1, 2, 4, 8)),
]


def _predict_single_ev(
    status_model: TClassifier,
    station_model: TClassifier | None,
    household: Household,
    ev_key: str,
    horizon: int,
) -> tuple[list[int], list[int], list[int]]:
    ev = getattr(household, ev_key)
    if ev is None:
        return [0] * horizon, [0] * horizon, [0] * horizon

    profile_date = getattr(household, f"{ev_key}_profile_date")
    work_day = getattr(household, f"{ev_key}_work_day")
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
        for _, value in sorted(
            household.history.get(f"{ev_key}_status", {}).items()
        )
        if _ < current_timestep
    ]
    station_history = [
        int(value)
        for _, value in sorted(
            household.history.get(f"{ev_key}_at_charging_station", {}).items()
        )
        if _ < current_timestep
    ]
    status_predictions = [current_status]
    home_predictions = [int(current_status == 0)]
    station_predictions = [current_station]

    for _ in range(horizon - 1):
        feature_data = {
            "timestep": current_timestep,
            "status": current_status,
            "status_history": status_history,
            "profile_date": profile_date,
            "work_day": work_day,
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
                f"Missing pooled EV status features: {sorted(missing_status)}"
            )
        next_status = int(
            status_model.predict(pd.DataFrame([status_row], columns=status_features))[0]
        )
        if next_status not in (0, 1, 2):
            raise ValueError(f"Pooled EV model predicted invalid status {next_status}")

        next_station = 0
        if work_day and next_status == 2 and station_model is not None:
            station_row = _build_ev_station_features(
                feature_data,
                required_features=station_features,
            )
            missing_station = set(station_features) - station_row.keys()
            if missing_station:
                raise ValueError(
                    f"Missing charging-station features: {sorted(missing_station)}"
                )
            next_station = int(
                station_model.predict(
                    pd.DataFrame([station_row], columns=station_features)
                )[0]
            )
            if next_station not in (0, 1):
                raise ValueError(
                    f"Charging-station model predicted invalid class {next_station}"
                )

        status_history.append(current_status)
        station_history.append(current_station)
        current_status = next_status
        current_station = next_station
        current_timestep += 1
        status_predictions.append(current_status)
        home_predictions.append(int(current_status == 0))
        station_predictions.append(current_station)

    return status_predictions, home_predictions, station_predictions


def predict_pooled_ev_status(
    status_model: TClassifier,
    station_model: TClassifier | None,
    household: Household,
    horizon: int,
    ev_key: str | None = None,
) -> dict[str, list[int]]:
    if ev_key not in (None, "ev1", "ev2"):
        raise ValueError("wrong ev_key, expected ev1 or ev2")

    ev_keys = (ev_key,) if ev_key is not None else ("ev1", "ev2")
    predictions: dict[str, list[int]] = {}
    for key in ev_keys:
        status, at_home, at_station = _predict_single_ev(
            status_model,
            station_model,
            household,
            key,
            horizon,
        )
        predictions[f"{key}_status"] = status
        predictions[f"{key}_at_home"] = at_home
        predictions[f"{key}_at_charging_station"] = at_station
    return predictions
