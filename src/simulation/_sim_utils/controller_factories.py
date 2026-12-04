

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal
from src.simulation.controllers.base_controller import BaseController
from src.simulation.controllers.mpc.config.device_buffer_config import DeviceBufferConfig
from src.simulation.controllers.mpc.mpc_controller import MPCController
from src.simulation.controllers.mpc.predictors.base_predictor import BasePredictor
from src.simulation.controllers.mpc.predictors.history_avg.history_avg_predictor import HistoryAveragePredictor
from src.simulation.controllers.mpc.predictors.ml.anchored.anchored_ml_predictor import AnchoredMLPredictor
from src.simulation.controllers.mpc.predictors.ml.longitudinal.longitudinal_ml_predictor import (
    LongitudinalMLPredictor,
    validate_longitudinal_station_model_coverage,
)
from src.simulation.controllers.mpc.predictors.ml.single_step.single_step_ml_predictor import SingleStepMLPredictor as RecursiveMLPredictor
from src.simulation.controllers.mpc.predictors.oracle.oracle_predictor import OraclePredictor
from src.simulation.controllers.stepwise.step_functions.basic_examples import no_control
from src.simulation.controllers.stepwise.step_functions.linear.linear import even_linear_policy, fast_charge_policy
from src.simulation.controllers.stepwise.step_functions.linear.price_aware_linear import price_aware_linear
from src.simulation.controllers.stepwise.step_functions.waterfall.waterfall import waterfall_policy
from src.simulation.controllers.stepwise.stepwise_controller import StepwiseController
from src.simulation.household import Household
from src.simulation.scenarios.scenario import Scenario
from src.runtime_config import RuntimeConfig
from typing import TypeVar
from xgboost import XGBClassifier, XGBRegressor
import re

TXGBModel = TypeVar("TXGBModel", XGBRegressor, XGBClassifier)
TLoadedModel = TypeVar("TLoadedModel")


def build_function_controller(
    household: Household,
    scenario: Scenario,
    *,
    name: str,
    step_function: Callable[..., dict],
) -> StepwiseController:
    _ = (household, scenario)
    return StepwiseController(name=name, step_function=step_function)


def make_function_controller( # factory for parallel runs
    name: str,
    step_function: Callable[..., dict],
) -> Callable[[Household, Scenario], StepwiseController]:
    return partial(build_function_controller, name=name, step_function=step_function)


def build_mpc_controller(
    household: Household,
    scenario: Scenario,
    *,
    name: str,
    horizon: int = 96,
    predictor: BasePredictor,
    duration_hours: float = 0.25,
    buffer_config: DeviceBufferConfig | None = None,
) -> MPCController:
    return MPCController(
        name=name,
        household=household,
        scenario=scenario,
        horizon=horizon,
        predictor=predictor,
        duration_hours=duration_hours,
        buffer_config=buffer_config,
    )


def make_mpc_controller(
    name: str,
    horizon: int=96,
    predictor: BasePredictor | None = None,
    duration_hours: float = 0.25,
    buffer_config: DeviceBufferConfig | None = None,
) -> Callable[[Household, Scenario], MPCController]:
    return partial(
        build_mpc_controller,
        name=name,
        horizon=horizon,
        predictor=predictor,
        duration_hours=duration_hours,
        buffer_config=buffer_config,
    )



def _load_xgb_model(model_path: Path, model_class: type[TXGBModel]) -> TXGBModel:
    model = model_class()
    try:
        model.load_model(Path(model_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load XGBoost model from '{model_path}'.") from exc
    return model


def _single_model_path(family: str, target: str) -> Path:
    family_key = str(family).lower()
    family_config = RuntimeConfig.MODEL_FAMILY_CONFIGS[family_key]
    model_dir = family_config.target_model_dirs[target]
    suffix = family_config.file_suffix

    preferred = Path(model_dir / f"model{suffix}")
    if preferred.exists():
        return preferred

    fallback = Path(model_dir / f"fold_1{suffix}")
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"Missing single model for {family_key}:{target}. Looked for {preferred} and {fallback}."
    )

def _load_composite_model_bank(
    target: str,
    model_class: type[TXGBModel],
    model_directories_by_target: dict[str, Path],
) -> dict[int, TXGBModel]:
    model_dir = model_directories_by_target[target] / "per_horizon_single_step"
    anchor_horizons = {
        "base_load": (1, 8, 16, 32, 64, 80),
        "pv_gen": (1, 8, 16, 32, 64),
        "ev1_status": (1,),
        "ev2_status": (1,),
    }
    if target not in anchor_horizons:
        raise ValueError(f"No anchor horizons configured for target '{target}'")
    model_bank: dict[int, TXGBModel] = {}
    missing_horizons = []
    for horizon in anchor_horizons[target]:
        model_path = model_dir / f"single_y{horizon}.json"
        if not model_path.is_file():
            missing_horizons.append(horizon)
            continue
        model_bank[horizon] = _load_xgb_model(model_path, model_class)
    if missing_horizons:
        raise FileNotFoundError(
            f"Missing required anchor models for '{target}' in '{model_dir}': "
            f"{missing_horizons}"
        )
    return model_bank


def _load_lateral_anchor_model_bank(
    dataset: Literal["load", "pv"],
    model_class: type[TXGBModel],
) -> dict[int, TXGBModel]:
    model_root = RuntimeConfig.ROOT_DIR / "models" / dataset
    model_path_by_horizon = {
        1: model_root / "lateral" / "y1" / "model.json",
        **{
            horizon: model_root
            / "per_horizon_single_step"
            / f"single_y{horizon}.json"
            for horizon in (
                (2, 4, 8, 16, 32, 64, 80)
                if dataset == "load"
                else (2, 4, 8, 16, 32, 64)
            )
        },
    }
    return {
        horizon: _load_xgb_model(model_path, model_class)
        for horizon, model_path in model_path_by_horizon.items()
    }


def _load_lateral_single_step_model(
    dataset: Literal["load", "pv"],
    model_class: type[TXGBModel],
) -> TXGBModel:
    model_path = (
        RuntimeConfig.ROOT_DIR
        / "models"
        / dataset
        / "lateral"
        / "y1"
        / "model.json"
    )
    return _load_xgb_model(model_path, model_class)


def _load_high_res_composite_model_bank(
    target: str,
    model_class: type[TXGBModel],
    model_directories_by_target: dict[str, Path],
) -> dict[int, TXGBModel]:
    model_dir = model_directories_by_target[target] / "per_horizon_single_step"
    model_paths = sorted(model_dir.glob("single_y*_high_res.json"))
    model_bank: dict[int, TXGBModel] = {}
    for model_path in model_paths:
        match = re.fullmatch(r"single_y(\d+)_high_res\.json", model_path.name)
        if match is not None:
            model_bank[int(match.group(1))] = _load_xgb_model(model_path, model_class)

    expected_horizons = set(range(1, 96))
    missing_horizons = expected_horizons - model_bank.keys()
    if missing_horizons:
        raise FileNotFoundError(
            f"Missing high-resolution per-horizon models for '{target}' in "
            f"'{model_dir}': {sorted(missing_horizons)}"
        )
    return model_bank


def build_single_step_predictor(
    model_directories_by_target: dict[str, Path],
) -> RecursiveMLPredictor:
    model_root = RuntimeConfig.ROOT_DIR / "models"
    return RecursiveMLPredictor(
        base_load_model=_load_lateral_single_step_model("load", XGBRegressor),
        pv_gen_model=_load_lateral_single_step_model("pv", XGBRegressor),
        ev_status_model=_load_xgb_model(
            model_root / "ev" / "lateral" / "y1" / "status.json",
            XGBClassifier,
        ),
        ev_station_model=_load_xgb_model(
            model_root / "ev" / "lateral" / "y1" / "charging_station.json",
            XGBClassifier,
        ),
    )


# def build_multi_step_predictor(
#     model_directories_by_target: dict[str, Path],
#     interpolation: Literal["linear", "recursive", "anchored_recursive"] = "linear",
# ) -> GlobalModelMLPredictor:
#     return GlobalModelMLPredictor(
#         base_load_model=_load_xgb_model(
#             model_directories_by_target["base_load"] / "multi_step" / "multi_step.json",
#             XGBRegressor,
#         ),
#         pv_gen_model=_load_xgb_model(
#             model_directories_by_target["pv_gen"] / "multi_step" / "multi_step.json",
#             XGBRegressor,
#         ),
#         ev1_model=_load_xgb_model(
#             model_directories_by_target["ev1_status"] / "multi_step" / "multi_step.json",
#             XGBClassifier,
#         ),
#         ev2_model=_load_xgb_model(
#             model_directories_by_target["ev2_status"] / "multi_step" / "multi_step.json",
#             XGBClassifier,
#         ),
#         base_load_interpolation=interpolation,
#         pv_gen_interpolation=interpolation,
#     )


# def build_multi_step_high_res_predictor(
#     model_directories_by_target: dict[str, Path],
# ) -> GlobalModelMLPredictor:
#     return GlobalModelMLPredictor(
#         base_load_model=_load_xgb_model(
#             model_directories_by_target["base_load"]
#             / "multi_step"
#             / "multi_step_(1-95).json",
#             XGBRegressor,
#         ),
#         pv_gen_model=_load_xgb_model(
#             model_directories_by_target["pv_gen"]
#             / "multi_step"
#             / "multi_step_(1-95).json",
#             XGBRegressor,
#         ),
#         ev1_model=_load_xgb_model(
#             model_directories_by_target["ev1_status"]
#             / "multi_step"
#             / "multi_step_(1-95).json",
#             XGBClassifier,
#         ),
#         ev2_model=_load_xgb_model(
#             model_directories_by_target["ev2_status"]
#             / "multi_step"
#             / "multi_step_(1-95).json",
#             XGBClassifier,
#         ),
#         prediction_horizons=tuple(range(1, 96)),
#     )


def build_multi_model_predictor(
    model_directories_by_target: dict[str, Path],
    interpolation: Literal["linear", "recursive", "anchored_recursive"] = "linear",
) -> AnchoredMLPredictor:
    model_root = RuntimeConfig.ROOT_DIR / "models" / "ev" / "lateral" / "y1"
    return AnchoredMLPredictor(
        base_load_model_bank=_load_lateral_anchor_model_bank(
            "load",
            XGBRegressor,
        ),
        pv_gen_model_bank=_load_lateral_anchor_model_bank(
            "pv",
            XGBRegressor,
        ),
        ev1_model_bank={},
        ev2_model_bank={},
        ev_status_model=_load_xgb_model(
            model_root / "status.json",
            XGBClassifier,
        ),
        ev_station_model=_load_xgb_model(
            model_root / "charging_station.json",
            XGBClassifier,
        ),
        base_load_interpolation=interpolation,
        pv_gen_interpolation=interpolation,
    )


def build_multi_model_high_res_predictor(
    model_directories_by_target: dict[str, Path],
) -> AnchoredMLPredictor:
    return AnchoredMLPredictor(
        base_load_model_bank=_load_high_res_composite_model_bank(
            "base_load",
            XGBRegressor,
            model_directories_by_target,
        ),
        pv_gen_model_bank=_load_high_res_composite_model_bank(
            "pv_gen",
            XGBRegressor,
            model_directories_by_target,
        ),
        ev1_model_bank=_load_high_res_composite_model_bank(
            "ev1_status",
            XGBClassifier,
            model_directories_by_target,
        ),
        ev2_model_bank=_load_high_res_composite_model_bank(
            "ev2_status",
            XGBClassifier,
            model_directories_by_target,
        ),
    )


def build_longitudinal_predictor(
    model_directories_by_target: dict[str, Path],
    *,
    prediction_mode: Literal["single_step", "multi_model"],
) -> LongitudinalMLPredictor:
    _ = model_directories_by_target
    model_root = RuntimeConfig.ROOT_DIR / "models"
    validate_longitudinal_station_model_coverage(
        model_root,
        RuntimeConfig.SOURCE_SQLITE_PATH,
    )
    if prediction_mode == "single_step":
        pv_gen_model_bank = {
            1: _load_lateral_single_step_model("pv", XGBRegressor)
        }
    else:
        pv_gen_model_bank = _load_lateral_anchor_model_bank("pv", XGBRegressor)
    return LongitudinalMLPredictor(
        model_root=model_root,
        pv_gen_model_bank=pv_gen_model_bank,
        prediction_mode=prediction_mode,
    )


def build_controller_factories(
    requested_names: list[str] | None = None,
) -> dict[str, Callable[[Household, Scenario], BaseController]]:
    available_names = {
        "no_control",
        "fast_charge",
        "even_linear",
        "price_aware_linear",
        "waterfall",
        "mpc_oracle",
        "mpc_history_avg",
        "mpc_single_step",
        "mpc_multi_step",
        "mpc_multi_step_recursive",
        "mpc_multi_step_anchored_recursive",
        "mpc_multi_model",
        "mpc_multi_model_recursive",
        "mpc_multi_model_anchored_recursive",
        "mpc_multi_step_high_res",
        "mpc_multi_model_high_res",
        "mpc_long_single_step",
        "mpc_long_multi_model",
    }
    selected_names = (
        available_names
        # - {"mpc_multi_step_high_res", "mpc_multi_model_high_res"}
        if requested_names is None
        else set(requested_names)
    )
    unknown_names = selected_names - available_names
    if unknown_names:
        raise ValueError(f"Unknown controllers: {sorted(unknown_names)}")

    factories: dict[str, Callable[[Household, Scenario], BaseController]] = {}
    function_controllers = {
        "no_control": no_control,
        "fast_charge": fast_charge_policy,
        "even_linear": even_linear_policy,
        "price_aware_linear": partial(
            price_aware_linear,
            base_behaviour="even_linear",
        ),
        "waterfall": waterfall_policy,
    }
    for name, step_function in function_controllers.items():
        if name in selected_names:
            factories[name] = make_function_controller(name, step_function)

    if "mpc_oracle" in selected_names:
        factories["mpc_oracle"] = make_mpc_controller(
            "mpc_oracle",
            horizon=96,
            predictor=OraclePredictor(),
        )
    if "mpc_history_avg" in selected_names:
        factories["mpc_history_avg"] = make_mpc_controller(
            "mpc_history_avg",
            predictor=HistoryAveragePredictor(conf_interval_frct=0.0),
        )

    if not any(
        name in selected_names
        for name in {
            "mpc_single_step",
            "mpc_multi_step",
            "mpc_multi_step_recursive",
            "mpc_multi_step_anchored_recursive",
            "mpc_multi_model",
            "mpc_multi_model_recursive",
            "mpc_multi_model_anchored_recursive",
            "mpc_multi_step_high_res",
            "mpc_multi_model_high_res",
            "mpc_long_single_step",
            "mpc_long_multi_model",
        }
    ):
        return factories

    model_directories_by_target = {
        "base_load": RuntimeConfig.ROOT_DIR / "models" / "load",
        "pv_gen": RuntimeConfig.ROOT_DIR / "models" / "pv",
        "ev1_status": RuntimeConfig.ROOT_DIR / "models" / "ev1",
        "ev2_status": RuntimeConfig.ROOT_DIR / "models" / "ev2",
    }
    predictor_builders = {
        "mpc_single_step": build_single_step_predictor,
        "mpc_multi_model": partial(
            build_multi_model_predictor,
            interpolation="linear",
        ),
        "mpc_multi_model_recursive": partial(
            build_multi_model_predictor,
            interpolation="recursive",
        ),
        "mpc_multi_model_anchored_recursive": partial(
            build_multi_model_predictor,
            interpolation="anchored_recursive",
        ),
        "mpc_multi_model_high_res": build_multi_model_high_res_predictor,
        "mpc_long_single_step": partial(
            build_longitudinal_predictor,
            prediction_mode="single_step",
        ),
        "mpc_long_multi_model": partial(
            build_longitudinal_predictor,
            prediction_mode="multi_model",
        ),
    }
    for name, build_predictor in predictor_builders.items():
        if name in selected_names:
            factories[name] = make_mpc_controller(
                name,
                horizon=96,
                predictor=build_predictor(model_directories_by_target),
            )

    return factories
