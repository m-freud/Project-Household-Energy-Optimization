from __future__ import annotations

from src.simulation.household import Household

# Predictors for EV-related profiles: status, driving load, and max charge.

def _history_values(household: Household, key: str) -> list[float]:
    history = household.history.get(key, {})
    if not history:
        return []
    return [float(history[timestep]) for timestep in sorted(history)]


def _average_non_zero(values: list[float], default: float = 0.0) -> float:
    non_zero = [float(value) for value in values if float(value) > 0.0]
    if non_zero:
        return float(sum(non_zero) / len(non_zero))
    return float(default)


def predict_ev_load(
    household: Household,
    horizon: int,
    ev_status: dict[str, list[int]],
) -> dict[str, list[float]]:
    """Predict EV driving load as average non-zero historical load masked by status.

    Rule:
    - estimate a single expected driving load per EV from non-zero history
    - apply it only on timesteps where predicted EV status is driving (1)
    """

    ev1_default = household.ev1_default_drive_load
    ev2_default = household.ev2_default_drive_load

    ev1_avg_drive_load = _average_non_zero(_history_values(household, "ev1_load"), default=ev1_default)
    ev2_avg_drive_load = _average_non_zero(_history_values(household, "ev2_load"), default=ev2_default)

    if len(ev_status["ev1_status"]) < horizon or len(ev_status["ev2_status"]) < horizon:
        raise ValueError(f"EV status predictions are shorter than the requested horizon: {horizon}")

    ev1_load_pred = [
        ev1_avg_drive_load if ev_status["ev1_status"][i] == 1 else 0.0
        for i in range(horizon)
    ]
    ev2_load_pred = [
        ev2_avg_drive_load if ev_status["ev2_status"][i] == 1 else 0.0
        for i in range(horizon)
    ]

    return {
        "ev1_load": ev1_load_pred,
        "ev2_load": ev2_load_pred,
    }


def predict_ev_max_charge(
    household: Household,
    horizon: int,
    ev_status: dict[str, list[int]],
) -> dict[str, list[float]]:
    """Predict EV max charge from home/station capacities masked by predicted EV status.

    Rule:
    - status 0 (home)   -> home max charge
    - status 3 (station)-> station max charge
    - otherwise        -> 0.0
    """

    ev1_home_max_charge = household.ev1_max_home_charge
    ev2_home_max_charge = household.ev2_max_home_charge
    ev1_station_max_charge = household.ev1_max_station_charge
    ev2_station_max_charge = household.ev2_max_station_charge

    if len(ev_status["ev1_status"]) < horizon or len(ev_status["ev2_status"]) < horizon:
        raise ValueError(f"EV status predictions are shorter than the requested horizon: {horizon}")

    ev1_max_pred = [
        ev1_home_max_charge if ev_status["ev1_status"][i] == 0
        else ev1_station_max_charge if ev_status["ev1_status"][i] == 3
        else 0.0
        for i in range(horizon)
    ]
    ev2_max_pred = [
        ev2_home_max_charge if ev_status["ev2_status"][i] == 0
        else ev2_station_max_charge if ev_status["ev2_status"][i] == 3
        else 0.0
        for i in range(horizon)
    ]

    return {
        "ev1_max_charge": ev1_max_pred,
        "ev2_max_charge": ev2_max_pred,
    }
