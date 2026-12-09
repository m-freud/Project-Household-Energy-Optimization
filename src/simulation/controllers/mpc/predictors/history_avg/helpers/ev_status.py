from __future__ import annotations

from collections import Counter

from src.simulation.household import Household


def predict_single_ev_status(
        household: Household,
        ev_key: str,
        horizon: int,
        )-> list[int]:
    """
    Predicts the status of a given EV (at_home, at_charging_station) for the given household and horizon.
    Uses list of state strings internally and translates to binary home/station profiles.
    """
    history = household.history.get(f"{ev_key}_status", {})

    # Collect observed statuses up to and including current timestep
    observed_statuses = [
        int(status) for t, status in history.items()
        if t <= household.current_timestep
    ]

    if observed_statuses:
        most_common_status = Counter(observed_statuses).most_common(1)[0][0]
    else:
        most_common_status = 0  # default to home when no history

    return [most_common_status] * horizon
    

def predict_ev_status(
    household: Household,
    horizon: int,
    ev_key: str | None=None
) -> dict[str, list[int]]:
    '''Predicts ev1 and ev2 status (at_home, at_charging_station) for the given household, horizon'''

    if ev_key in ["ev1", "ev2"]:
        ev_status = predict_single_ev_status(household, ev_key, horizon)
        return {
            f"{ev_key}_status": ev_status,
        }
    elif ev_key is not None:
        raise ValueError("wrong ev_key, expected ev1 or ev2")
    
    ev1_status = predict_single_ev_status(household, "ev1", horizon)
    ev2_status = predict_single_ev_status(household, "ev2", horizon)

    return {
        "ev1_status": ev1_status,
        "ev2_status": ev2_status,
    }