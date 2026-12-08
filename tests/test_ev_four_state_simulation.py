import numpy as np
import pytest

from src.simulation.controllers.mpc.mpc_controller import _ev_state_masks
from src.simulation.devices.ev import EV
from src.simulation.household import Household
from src.simulation.simulation import Simulation


def _ev(status):
    return EV(
        capacity=80.0,
        max_charge=7.0,
        max_discharge=0.0,
        efficiency=1.0,
        status=status,
    )


def test_ev_location_flags_are_derived_from_status():
    assert EV(80.0, 7.0, 0.0, 1.0).status == 2
    assert _ev(0).at_home
    assert not _ev(0).at_charging_station
    assert not _ev(2).at_home
    assert not _ev(2).at_charging_station
    assert not _ev(3).at_home
    assert _ev(3).at_charging_station

    with pytest.raises(ValueError, match="Invalid EV state"):
        _ev(4)


@pytest.mark.parametrize(
    ("status", "expected_soc", "expected_net_load", "expected_net_cost"),
    [
        (0, 1.0, 4.0, 4.0),
        (1, 0.0, 0.0, 0.0),
        (2, 0.0, 0.0, 0.0),
        (3, 1.0, 0.0, 8.0),
    ],
)
def test_household_applies_ev_power_by_state(
    status,
    expected_soc,
    expected_net_load,
    expected_net_cost,
):
    ev = _ev(status)
    ev.buy_price = 2.0
    household = Household(ev1=ev)
    household.buy_price = 1.0
    household.apply_controls({"ev1_power": 4.0, "ev2_power": 0.0})

    assert ev.soc == expected_soc
    assert household.net_load == expected_net_load
    assert household.net_cost == expected_net_cost


def test_simulation_syncs_state_and_checks_availability_profiles():
    simulation = Simulation.__new__(Simulation)
    simulation.current_timestep = 1
    simulation.household_profiles = {
        "base_load": [0.0],
        "pv_gen": [0.0],
        "buy_price": [0.0],
        "sell_price": [0.0],
        "ev1_status": [3],
        "ev1_at_home": [0],
        "ev1_at_charging_station": [1],
        "ev1_load": [0.0],
        "ev1_buy_price": [0.0],
        "ev1_max_charge": [7.0],
        "ev2_status": [2],
        "ev2_at_home": [0],
        "ev2_at_charging_station": [0],
        "ev2_load": [0.0],
        "ev2_buy_price": [0.0],
        "ev2_max_charge": [7.0],
    }
    household = Household(ev1=_ev(2), ev2=_ev(2))

    simulation.update_household_inputs(household)

    assert household.ev1.status == 3
    assert household.ev1.at_charging_station
    assert household.ev2.status == 2
    assert not household.ev2.at_home
    assert not household.ev2.at_charging_station

    simulation.household_profiles["ev1_at_charging_station"] = [0]
    with pytest.raises(ValueError, match="charging-station flag"):
        simulation.update_household_inputs(household)


def test_mpc_uses_all_four_states_for_location_and_drive_masks():
    home, station, driving = _ev_state_masks(
        [0, 1, 2, 3],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    )

    np.testing.assert_array_equal(home, [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(station, [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(driving, [0.0, 1.0, 0.0, 0.0])

    _, legacy_station, _ = _ev_state_masks([2], [0], [1])
    np.testing.assert_array_equal(legacy_station, [1.0])


def test_mpc_rejects_invalid_or_conflicting_ev_state_predictions():
    with pytest.raises(ValueError, match="states 0 through 3"):
        _ev_state_masks([4], [0], [0])
    with pytest.raises(ValueError, match="cannot be predicted"):
        _ev_state_masks([0], [1], [1])
