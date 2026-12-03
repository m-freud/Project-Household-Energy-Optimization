import numpy as np
import pandas as pd

from training.tuning import pred_hypam_sweep
from training.tuning import pv_ev_hypam_sweep


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value)


def _one_day_frame(target, values):
    frame = pd.DataFrame(
        {
            "profile_id": ["profile-1"] * 96,
            "household_id": ["household-1"] * 96,
            "date": ["2023-01-02"] * 96,
            "timestep": range(1, 97),
            "weekday_0": [0] * 96,
            "weekday_1": [1] * 96,
            "month_1": [1] * 96,
        }
    )
    frame[target] = values
    return frame


def test_load_lateral_sweep_excludes_all_targets_and_scores_y1():
    actual = np.full(96, 3.0)
    frame = _one_day_frame(
        "y1",
        [*actual[1:], -1.0],
    )
    frame["base_load"] = actual
    frame["next_value"] = [*actual[1:], -1.0]
    frame["y2"] = -1.0
    feature_columns = pred_hypam_sweep._get_feature_columns(frame)

    rmse, pooled_rmse, errors = pred_hypam_sweep._score_one_step(
        ConstantModel(4.0),
        frame,
        feature_columns,
        "validation",
    )

    assert "next_value" not in feature_columns
    assert "y1" not in feature_columns
    assert "y2" not in feature_columns
    assert "weekday_1" in feature_columns
    assert rmse == 1.0
    assert pooled_rmse == 1.0
    assert len(errors) == 95


def test_ev_lateral_sweep_scores_channel_neutral_y1():
    actual = np.tile([0, 1, 2], 32)
    frame = _one_day_frame("y1", [*actual[1:], -1])
    frame["status"] = actual
    frame["next_state"] = [*actual[1:], -1]

    metrics, errors = pv_ev_hypam_sweep._score_one_step(
        ConstantModel(0),
        frame,
        ["timestep", "status", "weekday_1", "month_1"],
        "ev",
        "validation",
    )

    assert metrics["accuracy"] == (errors["actual"] == 0).mean()
    assert set(errors["predicted"]) == {0}
    assert len(errors) == 95


def test_pv_lateral_sweep_scores_calendar_augmented_y1():
    actual = np.arange(96, dtype=float)
    frame = _one_day_frame("y1", [*actual[1:], -1.0])
    frame["pv_gen"] = actual

    metrics, errors = pv_ev_hypam_sweep._score_one_step(
        ConstantModel(0.0),
        frame,
        ["timestep", "pv_gen", "weekday_1", "month_1"],
        "pv",
        "validation",
    )

    assert metrics["rmse"] == metrics["pooled_rmse"]
    assert len(errors) == 95
