import json

import pandas as pd

from models import train_selected_models


def test_pv_direct_horizon_selects_best_100_tree_parameters(tmp_path, monkeypatch):
    tuning_root = tmp_path / "tuning"
    horizon_dir = tuning_root / "pv" / "step_8"
    horizon_dir.mkdir(parents=True)
    (horizon_dir / "best_params.json").write_text(
        json.dumps(
            {
                "params": {
                    "n_estimators": 200,
                    "max_depth": 5,
                    "learning_rate": 0.1,
                }
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "n_estimators": 100,
                "max_depth": 2,
                "learning_rate": 0.03,
                "validation_direct_rmse": 0.4,
            },
            {
                "n_estimators": 100,
                "max_depth": 4,
                "learning_rate": 0.05,
                "validation_direct_rmse": 0.2,
            },
            {
                "n_estimators": 200,
                "max_depth": 5,
                "learning_rate": 0.1,
                "validation_direct_rmse": 0.1,
            },
        ]
    ).to_csv(horizon_dir / "grid_results.csv", index=False)
    monkeypatch.setattr(train_selected_models, "TUNING_ROOT", tuning_root)

    params = train_selected_models._read_best_params("pv", 8)

    assert params == {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.05,
    }


def test_ev_model_is_four_class():
    model = train_selected_models._make_model(
        "ev",
        {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    )

    assert model.get_params()["objective"] == "multi:softprob"
    assert model.get_params()["num_class"] == 4
