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

    Placeholder rule:
    - estimate a single expected driving load per EV from non-zero history
    - apply it only on timesteps that are neither at home nor at station
    """

    ev1_default = household.ev1_default_drive_load
    ev2_default = household.ev2_default_drive_load

    ev1_avg_drive_load = _average_non_zero(_history_values(household, "ev1_load"), default=ev1_default)
    ev2_avg_drive_load = _average_non_zero(_history_values(household, "ev2_load"), default=ev2_default)

    ev1_load_pred: list[float] = []
    ev2_load_pred: list[float] = []

    if len(ev_status["ev1_at_home"]) < horizon or len(ev_status["ev1_at_charging_station"]) < horizon:
        raise ValueError(f"EV status predictions {len(ev_status['ev1_at_home'])} are shorter than the requested horizon: {horizon}")

    for i in range(horizon):
        if "ev1_status" in ev_status:
            ev1_driving = float(ev_status["ev1_status"][i] == 1)
        else:
            ev1_available = max(
                ev_status["ev1_at_home"][i],
                ev_status["ev1_at_charging_station"][i],
            )
            ev1_driving = 1.0 - ev1_available
        if "ev2_status" in ev_status:
            ev2_driving = float(ev_status["ev2_status"][i] == 1)
        else:
            ev2_available = max(
                ev_status["ev2_at_home"][i],
                ev_status["ev2_at_charging_station"][i],
            )
            ev2_driving = 1.0 - ev2_available

        ev1_load_pred.append(ev1_avg_drive_load * ev1_driving)
        ev2_load_pred.append(ev2_avg_drive_load * ev2_driving)

    return {
        "ev1_load": ev1_load_pred,
        "ev2_load": ev2_load_pred,
    }


def predict_ev_max_charge(
    household: Household,
    horizon: int,
    ev_status: dict[str, list[int]],
) -> dict[str, list[float]]:
    """Predict EV max charge from home/station capacities masked by predicted location."""

    ev1_home_max_charge = household.ev1_max_home_charge
    ev2_home_max_charge = household.ev2_max_home_charge
    ev1_station_max_charge = household.ev1_max_station_charge
    ev2_station_max_charge = household.ev2_max_station_charge

    ev1_max_pred = [
        ev1_home_max_charge * max(0.0, float(ev_status["ev1_at_home"][i]))
        + ev1_station_max_charge * max(0.0, float(ev_status["ev1_at_charging_station"][i]))
        for i in range(horizon)
    ]
    ev2_max_pred = [
        ev2_home_max_charge * max(0.0, float(ev_status["ev2_at_home"][i]))
        + ev2_station_max_charge * max(0.0, float(ev_status["ev2_at_charging_station"][i]))
        for i in range(horizon)
    ]

    return {
        "ev1_max_charge": ev1_max_pred,
        "ev2_max_charge": ev2_max_pred,
    }
