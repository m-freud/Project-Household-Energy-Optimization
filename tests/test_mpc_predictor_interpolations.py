from pathlib import Path

import pytest

from src.simulation._sim_utils import controller_factories


class StubModel:
    def predict(self, features):
        return [0.0] * len(features)


@pytest.mark.parametrize(
    "interpolation",
    ["linear", "recursive", "anchored_recursive"],
)
def test_multi_model_predictor_configures_load_and_pv_interpolation(
    monkeypatch,
    interpolation,
):
    model_directories = {
        target: Path(target)
        for target in ("base_load", "pv_gen", "ev1_status", "ev2_status")
    }
    stub_model = StubModel()

    def load_model(_path, _model_class):
        _ = (_path, _model_class)
        return stub_model

    def load_model_bank(_target, _model_class, _directories):
        _ = (_target, _model_class, _directories)
        return {horizon: stub_model for horizon in (1, 8, 16, 32, 64)}

    monkeypatch.setattr(controller_factories, "_load_xgb_model", load_model)
    monkeypatch.setattr(controller_factories, "_load_composite_model_bank", load_model_bank)

    predictor = controller_factories.build_multi_model_predictor(
        model_directories,
        interpolation=interpolation,
    )

    assert predictor.base_load_interpolation == interpolation
    assert predictor.pv_gen_interpolation == interpolation
    if interpolation == "anchored_recursive":
        assert predictor.ev1_interpolation == "recursive"
        assert predictor.ev2_interpolation == "recursive"


def test_controller_factories_expose_renamed_and_recursive_mpc_names(monkeypatch):
    stub_predictor = object()

    def build_stub_predictor(*args, **kwargs):
        _ = (args, kwargs)
        return stub_predictor

    for builder_name in (
        "build_single_step_predictor",
        "build_multi_model_predictor",
    ):
        monkeypatch.setattr(
            controller_factories,
            builder_name,
            build_stub_predictor,
        )

    requested_names = [
        "mpc_single_step",
        "mpc_multi_model",
        "mpc_multi_model_recursive",
        "mpc_multi_model_anchored_recursive",
    ]

    factories = controller_factories.build_controller_factories(requested_names)

    assert set(factories) == set(requested_names)
    for removed_name in (
        "mpc_multi_step",
        "mpc_multi_step_recursive",
        "mpc_multi_step_anchored_recursive",
        "mpc_multi_step_high_res",
    ):
        with pytest.raises(ValueError, match=removed_name):
            controller_factories.build_controller_factories([removed_name])
    with pytest.raises(ValueError, match="mpc_composite_horizons"):
        controller_factories.build_controller_factories(["mpc_composite_horizons"])


def test_high_resolution_controllers_are_opt_in_until_models_are_trained(monkeypatch):
    def build_stub_predictor(*args, **kwargs):
        _ = (args, kwargs)
        return object()

    for builder_name in (
        "build_single_step_predictor",
        "build_multi_model_predictor",
        "build_longitudinal_predictor",
    ):
        monkeypatch.setattr(
            controller_factories,
            builder_name,
            build_stub_predictor,
        )

    factories = controller_factories.build_controller_factories()

    assert "mpc_multi_model_high_res" not in factories
