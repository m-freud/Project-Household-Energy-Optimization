import pytest

from models.train_longitudinal_models import _make_status_model


def test_status_model_uses_binary_objective_when_entity_has_two_classes():
    model = _make_status_model(
        [0, 1],
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    )

    assert model.get_params()["objective"] == "binary:logistic"
    assert model.get_params()["n_estimators"] == 100


def test_status_model_uses_three_class_objective_when_entity_has_all_states():
    model = _make_status_model(
        [0, 1, 2],
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    )

    assert model.get_params()["objective"] == "multi:softprob"
    assert model.get_params()["num_class"] == 3


def test_status_model_rejects_non_contiguous_classes():
    with pytest.raises(ValueError, match="contiguous classes"):
        _make_status_model(
            [0, 2],
            {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
        )
