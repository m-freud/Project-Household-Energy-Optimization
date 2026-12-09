import pandas as pd
import pytest
from xgboost import XGBClassifier

from models.train_longitudinal_models import _fit_and_save, _make_status_model
from src.simulation.controllers.mpc.predictors.ml.longitudinal.longitudinal_ml_predictor import (
    LongitudinalMLPredictor,
)


def test_status_model_uses_binary_objective_when_entity_has_two_classes():
    model = _make_status_model(
        [0, 1],
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    )

    assert model.get_params()["objective"] == "binary:logistic"
    assert model.get_params()["n_estimators"] == 100


def test_status_model_uses_four_class_objective_when_entity_has_all_states():
    model = _make_status_model(
        [0, 1, 2, 3],
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    )

    assert model.get_params()["objective"] == "multi:softprob"
    assert model.get_params()["num_class"] == 4


def test_status_model_supports_non_contiguous_states_and_round_trips(tmp_path):
    classes = [0, 1, 3]
    model = _make_status_model(
        classes,
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    )
    assert model.get_params()["objective"] == "multi:softprob"
    assert model.get_params()["num_class"] == 3

    features = pd.DataFrame({"x": [0.0, 1.0, 2.0, 0.1, 1.1, 2.1]})
    targets = pd.Series([0, 1, 3, 0, 1, 3])
    model_path = tmp_path / "status.json"
    _fit_and_save(
        model,
        features,
        targets,
        model_path,
        model_name="EV non-contiguous test",
        class_labels=classes,
    )

    loaded = XGBClassifier()
    loaded.load_model(model_path)
    assert [
        LongitudinalMLPredictor._decode_predicted_status(loaded, idx)
        for idx in (0, 1, 2)
    ] == [0, 1, 3]


@pytest.mark.parametrize("labels", [[0], [0, 4]])
def test_status_model_rejects_invalid_state_sets(labels):
    with pytest.raises(ValueError, match="valid states in 0..3"):
        _make_status_model(
            labels,
            {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
        )
