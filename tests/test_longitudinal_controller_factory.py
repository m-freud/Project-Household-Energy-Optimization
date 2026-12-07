import sqlite3

from src.simulation._sim_utils import controller_factories
from src.simulation.household import Household
from src.simulation.scenarios.scenario import default_scenario


class StubModel:
    def predict(self, features):
        return [0.0] * len(features)


def test_longitudinal_controller_variants_are_registered(monkeypatch, tmp_path):
    stub_model = StubModel()
    runtime_database = tmp_path / "source_runtime.db"
    with sqlite3.connect(runtime_database) as connection:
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
    monkeypatch.setattr(
        controller_factories.RuntimeConfig,
        "ROOT_DIR",
        tmp_path,
    )
    monkeypatch.setattr(
        controller_factories.RuntimeConfig,
        "SOURCE_SQLITE_PATH",
        runtime_database,
    )
    monkeypatch.setattr(
        controller_factories,
        "_load_lateral_anchor_model_bank",
        lambda _dataset, _model_class: {horizon: stub_model for horizon in (1, 2)},
    )
    monkeypatch.setattr(
        controller_factories,
        "_load_xgb_model",
        lambda _path, _model_class: stub_model,
    )

    factories = controller_factories.build_controller_factories(
        [
            "mpc_long_single_step",
            "mpc_long_multi_model",
            "mpc_multi_model",
        ]
    )
    single_step_controller = factories["mpc_long_single_step"](
        Household(),
        default_scenario,
    )
    multi_model_controller = factories["mpc_long_multi_model"](
        Household(),
        default_scenario,
    )
    approach_a_controller = factories["mpc_multi_model"](
        Household(),
        default_scenario,
    )

    assert single_step_controller.name == "mpc_long_single_step"
    assert single_step_controller.predictor.prediction_mode == "single_step"
    assert single_step_controller.predictor.base_load_interpolation == "recursive"
    assert set(single_step_controller.predictor.pv_gen_model_bank) == {1}
    assert multi_model_controller.name == "mpc_long_multi_model"
    assert multi_model_controller.predictor.prediction_mode == "multi_model"
    assert multi_model_controller.predictor.base_load_interpolation == "linear"
    assert set(multi_model_controller.predictor.pv_gen_model_bank) == {1, 2}
    assert approach_a_controller.name == "mpc_multi_model"
