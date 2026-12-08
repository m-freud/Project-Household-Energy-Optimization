import pandas as pd

from src.simulation.controllers.mpc.predictors.ml.single_step.helpers.pooled_ev_status import (
    predict_pooled_ev_status,
)
from src.simulation.controllers.mpc.predictors.shared.ev_profiles import predict_ev_load
from src.simulation.devices.ev import EV
from src.simulation.household import Household


class SequenceModel:
    def __init__(self, predictions):
        self.predictions = iter(predictions)

    def predict(self, features):
        assert isinstance(features, pd.DataFrame)
        return [next(self.predictions)]


class UnexpectedCallModel:
    def predict(self, _features):
        raise AssertionError("station model must not run on a non-work day")


def _household(work_day):
    household = Household(
        ev1=EV(
            capacity=80.0,
            max_charge=7.0,
            max_discharge=0.0,
            efficiency=1.0,
            at_home=True,
            name="ev1",
            status=0,
        )
    )
    household.ev1_profile_date = "2006-02-02"
    household.ev1_work_day = work_day
    household.ev1.default_drive_load = 2.0
    return household


def test_pooled_status_and_station_models_are_separate():
    predictions = predict_pooled_ev_status(
        status_model=SequenceModel([2, 1]),
        station_model=SequenceModel([1]),
        household=_household(True),
        horizon=3,
    )

    assert predictions["ev1_status"] == [0, 2, 1]
    assert predictions["ev1_at_home"] == [1, 0, 0]
    assert predictions["ev1_at_charging_station"] == [0, 1, 0]
    loads = predict_ev_load(_household(True), 3, predictions)
    assert loads["ev1_load"] == [0.0, 0.0, 2.0]


def test_non_work_days_never_call_the_station_model():
    predictions = predict_pooled_ev_status(
        status_model=SequenceModel([2]),
        station_model=UnexpectedCallModel(),
        household=_household(False),
        horizon=2,
        ev_key="ev1",
    )

    assert predictions["ev1_status"] == [0, 2]
    assert predictions["ev1_at_charging_station"] == [0, 0]


def test_pooled_predictor_maps_current_station_state_for_legacy_classifier():
    household = _household(True)
    household.ev1.status = 3

    predictions = predict_pooled_ev_status(
        status_model=SequenceModel([]),
        station_model=None,
        household=household,
        horizon=1,
        ev_key="ev1",
    )

    assert predictions["ev1_status"] == [2]
    assert predictions["ev1_at_charging_station"] == [1]


def test_parked_without_station_does_not_consume_driving_energy():
    household = _household(True)
    household.ev1.status = 2
    household.ev1.load = 2.0
    initial_soc = household.ev1.soc

    household.apply_controls({"ev1_power": 0.0, "ev2_power": 0.0, "bess_power": 0.0})

    assert household.ev1.soc == initial_soc
