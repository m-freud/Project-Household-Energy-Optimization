import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.simulation.controllers.mpc.predictors.ml.longitudinal.longitudinal_ml_predictor import (
    LOAD_ANCHOR_HORIZONS,
    LongitudinalMLPredictor,
    validate_longitudinal_station_model_coverage,
)
from src.simulation.devices.ev import EV
from src.simulation.household import Household
from src.simulation.simulation import _load_runtime_model_assignments
from tests.profile_mpc_performance import _Profiler


class SequenceModel:
    def __init__(self, predictions):
        self.predictions = iter(predictions)

    def predict(self, features):
        assert isinstance(features, pd.DataFrame)
        return [next(self.predictions)]


def _predictor(tmp_path):
    return LongitudinalMLPredictor(
        model_root=tmp_path,
        pv_gen_model_bank={},
    )


def _household():
    household = Household(
        ev1=EV(
            capacity=80.0,
            max_charge=7.0,
            max_discharge=0.0,
            efficiency=1.0,
            at_home=True,
            name="ev1",
            status=0,
        ),
        ev2=EV(
            capacity=80.0,
            max_charge=7.0,
            max_discharge=0.0,
            efficiency=1.0,
            at_home=True,
            name="ev2",
            status=0,
        ),
    )
    household.ev1_veh_id = "vehicle-a"
    household.ev2_veh_id = "vehicle-b"
    household.ev1_profile_date = "2006-02-02"
    household.ev2_profile_date = "2006-02-03"
    household.ev1_work_day = True
    household.ev2_work_day = False
    return household


def test_load_model_banks_are_routed_and_cached_by_source_id(tmp_path, monkeypatch):
    predictor = _predictor(tmp_path)
    loaded_paths = []

    def load_model(path, model_class):
        loaded_paths.append((Path(path), model_class))
        return object()

    monkeypatch.setattr(predictor, "_load_model", load_model)

    first_bank = predictor._load_load_bank("100")
    assert predictor._load_load_bank("100") is first_bank
    second_bank = predictor._load_load_bank("200")

    assert len(first_bank) == len(second_bank) == len(LOAD_ANCHOR_HORIZONS)
    assert {path.parts[-3] for path, _ in loaded_paths[:8]} == {"entity-100"}
    assert {path.parts[-3] for path, _ in loaded_paths[8:]} == {"entity-200"}


def test_single_step_mode_loads_only_the_entity_y1_model(tmp_path, monkeypatch):
    predictor = LongitudinalMLPredictor(
        model_root=tmp_path,
        pv_gen_model_bank={1: object()},
        prediction_mode="single_step",
    )
    loaded_paths = []

    def load_model(path, model_class):
        loaded_paths.append((Path(path), model_class))
        return object()

    monkeypatch.setattr(predictor, "_load_model", load_model)

    model_bank = predictor._load_load_bank("100")

    assert set(model_bank) == {1}
    assert loaded_paths == [
        (
            tmp_path / "load" / "longitudinal" / "entity-100" / "y1" / "model.json",
            XGBRegressor,
        )
    ]
    assert predictor.base_load_interpolation == "recursive"


def test_profile_wraps_models_loaded_lazily():
    class LazyModel:
        def predict(self, _features):
            return [0]

    class LazyPredictor:
        def _load_model(self, _model_path, _model_class):
            return LazyModel()

        def predict(self):
            model = self._load_model(
                Path("models/ev/longitudinal/entity-100/y1/status.json"),
                object,
            )
            return model.predict([[0]])

    predictor = LazyPredictor()
    profiler = _Profiler(predictor)

    predictor.predict()

    snapshot = profiler.snapshot()
    assert snapshot["model_calls"]["longitudinal:entity-100:y1:status"] == 1
    profiler.restore()


def test_missing_entity_model_fails_with_its_path(tmp_path):
    predictor = _predictor(tmp_path)

    with pytest.raises(FileNotFoundError, match="Missing longitudinal model"):
        predictor._load_load_bank("missing-source")
    with pytest.raises(FileNotFoundError, match="Missing longitudinal model"):
        predictor._load_ev_models("missing-vehicle")


def test_ev_models_are_selected_by_vehicle_id_and_station_is_only_used_when_needed(
    tmp_path,
):
    predictor = _predictor(tmp_path)
    predictor._ev_status_models_by_vehicle["vehicle-a"] = SequenceModel([2, 1])
    predictor._ev_station_models_by_vehicle["vehicle-a"] = SequenceModel([1])
    predictor._ev_status_models_by_vehicle["vehicle-b"] = SequenceModel([0, 0])
    predictor._ev_station_models_by_vehicle["vehicle-b"] = None

    predictions = predictor.predict_ev_status(_household(), horizon=3)

    assert predictions["ev1_at_home"] == [1, 0, 0]
    assert predictions["ev1_at_charging_station"] == [0, 1, 0]
    assert predictions["ev2_at_home"] == [1, 1, 1]
    assert predictions["ev2_at_charging_station"] == [0, 0, 0]


def test_longitudinal_predictor_accepts_canonical_station_state(tmp_path):
    predictor = _predictor(tmp_path)
    predictor._ev_status_models_by_vehicle["vehicle-a"] = SequenceModel([])
    predictor._ev_station_models_by_vehicle["vehicle-a"] = None
    household = _household()
    household.ev1.status = 3

    predictions = predictor.predict_ev_status(household, horizon=1, ev_key="ev1")

    assert predictions["ev1_at_home"] == [0]
    assert predictions["ev1_at_charging_station"] == [1]


def test_missing_station_model_fails_if_runtime_workday_requires_it(tmp_path):
    predictor = _predictor(tmp_path)
    predictor._ev_status_models_by_vehicle["vehicle-a"] = SequenceModel([2])
    predictor._ev_station_models_by_vehicle["vehicle-a"] = None

    with pytest.raises(RuntimeError, match="no charging-station model"):
        predictor.predict_ev_status(_household(), horizon=2, ev_key="ev1")


def test_runtime_profile_assignments_reach_household_model_ids():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE runtime_load_profiles "
        "(household_id INTEGER, source_household_id TEXT, date TEXT)"
    )
    connection.execute(
        "CREATE TABLE psrc_runtime_profiles "
        "(ev_num INTEGER, household_id INTEGER, veh_id TEXT, date TEXT, work_day INTEGER)"
    )
    connection.execute(
        "INSERT INTO runtime_load_profiles VALUES (1, 'source-12', '2018-01-02')"
    )
    connection.executemany(
        "INSERT INTO psrc_runtime_profiles VALUES (?, 1, ?, ?, ?)",
        [
            (1, "vehicle-a", "2006-02-02", 1),
            (2, "vehicle-b", "2006-02-03", 0),
        ],
    )
    household = Household(household_id=1)

    _load_runtime_model_assignments(connection.cursor(), 1, household)

    assert household.base_load_source_household_id == "source-12"
    assert household.base_load_profile_date == "2018-01-02"
    assert household.ev1_veh_id == "vehicle-a"
    assert household.ev1_profile_date == "2006-02-02"
    assert household.ev1_work_day is True
    assert household.ev2_veh_id == "vehicle-b"
    assert household.ev2_profile_date == "2006-02-03"
    assert household.ev2_work_day is False
    connection.close()


def test_missing_station_model_is_only_allowed_without_runtime_workdays(tmp_path):
    database = tmp_path / "source_runtime.db"
    model_root = tmp_path / "models"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE psrc_runtime_profiles (
                ev_num INTEGER,
                household_id INTEGER,
                veh_id TEXT,
                date TEXT,
                work_day INTEGER
            )
            """
        )
        connection.execute(
            "INSERT INTO psrc_runtime_profiles VALUES (1, 1, 'vehicle-a', '2020-01-01', 0)"
        )

    validate_longitudinal_station_model_coverage(model_root, database)

    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE psrc_runtime_profiles SET work_day = 1 WHERE veh_id = 'vehicle-a'"
        )
    with pytest.raises(FileNotFoundError, match="runtime workdays"):
        validate_longitudinal_station_model_coverage(model_root, database)
