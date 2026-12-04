from types import SimpleNamespace

import numpy as np
import pytest

from src.simulation.controllers.mpc.mpc_controller import MPCController
from src.simulation.devices.ev import EV
from src.simulation.household import Household
from src.simulation.scenarios.scenario import default_scenario


class RecordingPredictor:
    def __init__(self):
        self.requested_horizon = None

    def predict(self, _household, horizon):
        self.requested_horizon = horizon
        values = [1.0] * horizon
        return {
            "base_load": values,
            "pv_gen": values,
            "buy_price": values,
            "sell_price": values,
            "ev1_status": [1] * horizon,
            "ev1_load": [2.0] * horizon,
            "ev1_at_home": [0] * horizon,
            "ev1_at_charging_station": [0] * horizon,
            "ev1_max_charge": [7.0] * horizon,
            "ev1_buy_price": values,
            "ev2_load": values,
            "ev2_at_home": [0] * horizon,
            "ev2_at_charging_station": [0] * horizon,
            "ev2_max_charge": values,
            "ev2_buy_price": values,
        }


class NoOpProblem:
    status = "optimal"

    def solve(self, **_kwargs):
        return None


@pytest.mark.parametrize(
    ("current_timestep", "expected_horizon"),
    [(1, 96), (95, 2), (96, 1)],
)
def test_mpc_predicts_only_through_end_of_day_and_masks_tail_drive(
    current_timestep,
    expected_horizon,
):
    household = Household(
        household_id=1,
        start_time=current_timestep,
        scenario=default_scenario,
        ev1=EV(
            capacity=80.0,
            max_charge=7.0,
            max_discharge=0.0,
            efficiency=1.0,
            at_home=False,
            name="ev1",
            status=1,
        ),
    )
    predictor = RecordingPredictor()
    controller = MPCController(
        name="test",
        household=household,
        predictor=predictor,
        scenario=default_scenario,
    )

    def skip_problem_compilation(_horizon):
        controller._params = {
            name: SimpleNamespace(value=None)
            for name in (
                "base_load",
                "pv_gen",
                "buy_price",
                "sell_price",
                "ev1_soc0",
                "ev1_effective_max_charge",
                "ev1_home_mask",
                "ev1_drive_load",
                "ev1_station_price",
                "ev1_target_lb",
            )
        }
        controller._vars = {}
        controller._problem = NoOpProblem()

    controller._ensure_compiled_problem = skip_problem_compilation

    controller.set_controls(household, default_scenario)

    assert predictor.requested_horizon == expected_horizon
    expected_drive_load = np.zeros(96)
    expected_drive_load[:expected_horizon] = 2.0
    np.testing.assert_array_equal(
        controller._params["ev1_drive_load"].value,
        expected_drive_load,
    )
