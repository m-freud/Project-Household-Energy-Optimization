from __future__ import annotations

from functools import partial
import math
import pickle
from pathlib import Path
from typing import TypeVar

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from xgboost import XGBClassifier, XGBRegressor 

from src.runtime_config import RuntimeConfig
from src.simulation.controllers.mpc.predictors.history_avg.history_avg_predictor import HistoryAveragePredictor
from src.simulation.controllers.mpc.predictors.base_predictor import BasePredictor
from src.simulation.controllers.mpc.predictors.ml.single_step.single_step_ml_predictor import SingleStepMLPredictor
from src.simulation.controllers.mpc.predictors.oracle.oracle_predictor import OraclePredictor
from src.simulation._sim_utils.controller_factories import (
    build_longitudinal_predictor,
    build_multi_model_predictor,
    build_single_step_predictor,
)
from src.simulation.run_context import RunContext
from src.simulation.scenarios.scenario import default_scenario
from src.simulation.simulation import Simulation
from src.sqlite_connection import (
    create_source_connection,
    load_source_avg_profile,
)


TXGBModel = TypeVar("TXGBModel", XGBRegressor, XGBClassifier)
TLoadedModel = TypeVar("TLoadedModel")


PREDICTOR_OPTIONS = {
    "oracle": "oracle",
    "history_avg": "history_avg",
    # "xgb": "xgb (base load + pv gen + ev status)",
    # "rf": "random forest (base load + pv gen + ev status)",
    # "ridge": "ridge (base load + pv gen + ev status)",
    "single_step": "single_step (recursive ML)",
    "multi_model": "multi_model (linear interpolation)",
    "multi_model_recursive": "multi_model (recursive interpolation)",
    "multi_model_anchored_recursive": "multi_model (anchored recursive interpolation)",
    "long_single_step": "long_single_step (longitudinal ML)",
    "long_multi_model": "long_multi_model (longitudinal ML)",
}

PROFILE_OPTIONS = [
    "base_load",
    "pv_gen",
    "ev1_load",
    "ev2_load",
    "ev1_status",
    "ev2_status",
    "ev1_at_home",
    "ev1_at_charging_station",
    "ev2_at_home",
    "ev2_at_charging_station",
    "buy_price",
    "sell_price",
    "ev1_buy_price",
    "ev2_buy_price",
    "ev1_max_charge",
    "ev2_max_charge",
]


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


@st.cache_resource(show_spinner=False)
def _load_xgb_model(model_path: Path, model_class: type[TXGBModel]) -> TXGBModel:
    model = model_class()
    model.load_model(str(model_path))
    return model


@st.cache_resource(show_spinner=False)
def _load_pickle_model(model_path: Path):
    with open(model_path, "rb") as fh:
        return pickle.load(fh)


@st.cache_resource(show_spinner=False)
def _load_predictor(family: str) -> SingleStepMLPredictor:
    family_key = str(family).lower()
    if family_key == "xgb":
        base_load_model = _load_xgb_model(_single_model_path("xgb", "base_load"), XGBRegressor)
        pv_gen_model = _load_xgb_model(_single_model_path("xgb", "pv_gen"), XGBRegressor)
        ev1_status_model = _load_xgb_model(_single_model_path("xgb", "ev1_status"), XGBClassifier)
        ev2_status_model = _load_xgb_model(_single_model_path("xgb", "ev2_status"), XGBClassifier)
    elif family_key in {"rf", "ridge"}:
        base_load_model = _load_pickle_model(_single_model_path(family_key, "base_load"))
        pv_gen_model = _load_pickle_model(_single_model_path(family_key, "pv_gen"))
        ev1_status_model = _load_pickle_model(_single_model_path(family_key, "ev1_status"))
        ev2_status_model = _load_pickle_model(_single_model_path(family_key, "ev2_status"))
    else:
        valid = ", ".join(sorted(RuntimeConfig.MODEL_FAMILY_CONFIGS.keys()))
        raise ValueError(f"Unknown model family '{family_key}'. Expected one of: {valid}")

    return SingleStepMLPredictor(
        base_load_model=base_load_model,
        pv_gen_model=pv_gen_model,
        ev1_status_model=ev1_status_model,
        ev2_status_model=ev2_status_model,
    )


@st.cache_resource(show_spinner=False)
def _load_trained_mpc_predictor(predictor_name: str) -> BasePredictor:
    builders = {
        "single_step": build_single_step_predictor,
        "multi_model": build_multi_model_predictor,
        "multi_model_recursive": partial(
            build_multi_model_predictor,
            interpolation="recursive",
        ),
        "multi_model_anchored_recursive": partial(
            build_multi_model_predictor,
            interpolation="anchored_recursive",
        ),
        "long_single_step": partial(build_longitudinal_predictor, prediction_mode="single_step"),
        "long_multi_model": partial(build_longitudinal_predictor, prediction_mode="multi_model"),
    }
    try:
        build_predictor = builders[predictor_name]
    except KeyError as exc:
        raise ValueError(f"Unknown trained MPC predictor: {predictor_name}") from exc
    return build_predictor()


def _build_predictor(
    predictor_name: str,
    conf_interval_width: float,
):
    if predictor_name == "history_avg":
        return HistoryAveragePredictor(
            conf_interval_frct=conf_interval_width,
        )
    if predictor_name in {"xgb", "rf", "ridge"}:
        return _load_predictor(predictor_name)
    if predictor_name in {
        "single_step",
        "multi_model",
        "multi_model_recursive",
        "multi_model_anchored_recursive",
        "long_single_step",
        "long_multi_model",
    }:
        return _load_trained_mpc_predictor(predictor_name)
    if predictor_name == "oracle":
        return OraclePredictor()
    raise ValueError(f"Unknown predictor: {predictor_name}")


@st.cache_data(show_spinner=False)
def _compute_snapshot(
    household_id: int,
    predictor_name: str,
    timestep: int,
    horizon: int,
    conf_interval_width: float,
) -> tuple[dict[str, list[float]], dict[str, list[float]], int]:
    scenario = default_scenario

    predictor = _build_predictor(
        predictor_name=predictor_name,
        conf_interval_width=conf_interval_width,
    )

    connection = create_source_connection()
    try:
        sim = Simulation(connection, ensure_log_tables=False)
        run_context = RunContext(scenario=scenario, start_time=1)
        household = sim.create_household(household_id, run_context)

        current_timestep = max(1, min(96, int(timestep)))
        for period in range(1, current_timestep + 1):
            sim.current_timestep = period
            sim.update_household_inputs(household)
            household.update_history()

        effective_horizon = max(1, min(int(horizon), 96 - current_timestep + 1))
        predicted = predictor.predict(household, effective_horizon)

        actual = household.oracle_profiles
        return actual, predicted, effective_horizon
    finally:
        connection.close()


def _full_day_prediction_series(
    predicted_values: list[float],
    timestep: int,
    horizon: int,
) -> list[float]:
    full = [math.nan] * 96
    start_idx = max(0, min(95, int(timestep) - 1))
    stop_idx = min(96, start_idx + int(horizon))
    for idx in range(start_idx, stop_idx):
        pred_idx = idx - start_idx
        if pred_idx < len(predicted_values):
            full[idx] = float(predicted_values[pred_idx])
    return full


@st.cache_data(show_spinner=False)
def _load_source_avg_curve(table_name: str) -> list[float]:
    df = load_source_avg_profile(table_name)
    if df.empty:
        return []
    return [float(value) for value in df["value"].tolist()]

def _status_key_for_profile(profile_name: str) -> str | None:
    if profile_name.startswith("ev") and profile_name.endswith("_at_home"):
        return profile_name.split("_at_home")[0] + "_status"
    if profile_name.startswith("ev") and profile_name.endswith("_at_charging_station"):
        return profile_name.split("_at_charging_station")[0] + "_status"
    return None


def _derive_profile_from_status(values: list, profile_name: str) -> list[float]:
    status_key = _status_key_for_profile(profile_name)
    if status_key is None:
        return [float(v) for v in values]
    if profile_name.endswith("_at_home"):
        return [1.0 if int(v) == 0 else 0.0 for v in values]
    if profile_name.endswith("_at_charging_station"):
        return [1.0 if int(v) == 3 else 0.0 for v in values]
    if profile_name.endswith("_driving"):
        return [1.0 if int(v) == 1 else 0.0 for v in values]
    return [float(v) for v in values]
    # compact = re.sub(r"\s+", "_", value.strip().lower())
    # compact = re.sub(r"[^a-z0-9_\-]", "", compact)
    # return compact.strip("_-")


def render_prediction_explorer(
    household_ids: list[int],
) -> None:
    st.header("Prediction Explorer")

    only_show_test_ids = st.checkbox("Only show test ids", value=False)
    test_household_ids = getattr(RuntimeConfig, "RUNTIME_SIM_PLAYER_IDS", [])

    available_household_ids = list(test_household_ids) if only_show_test_ids else list(household_ids)
    if not available_household_ids:
        st.warning("No household ids available for the selected filter.")
        return

    c1, c2, c3 = st.columns([1, 2, 3], gap="large")

    with c1:
        household_key = "pred_household_test" if only_show_test_ids else "pred_household_all"
        selected_household_id = st.selectbox(
            "Household",
            options=available_household_ids,
            index=0,
            key=household_key,
        )
    with c2:
        selected_predictors = st.multiselect(
            "Predictors",
            options=list(PREDICTOR_OPTIONS.keys()),
            default=["history_avg"],
            key="pred_predictors",
            format_func=lambda value: PREDICTOR_OPTIONS[value],
        )
    with c3:
        selected_profiles = st.multiselect(
            "Profiles",
            options=PROFILE_OPTIONS,
            default=["base_load"],
            key="pred_profiles",
        )

    if not selected_predictors:
        st.info("Select at least one predictor.")
        return
    if not selected_profiles:
        st.info("Select at least one profile.")
        return

    with st.expander("Predictor settings", expanded=False):
        conf_interval_width = float(
            st.slider("confidence interval", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
        )
        show_pv_unavailable_shadow = st.checkbox("Show PV unavailable shadow", value=True)

    t_key = "pred_timestep"
    if t_key not in st.session_state:
        st.session_state[t_key] = 42

    nav1, nav2, nav3, nav4 = st.columns([1, 1, 5, 2])
    with nav1:
        if st.button("<- Prev", width="stretch"):
            st.session_state[t_key] = max(1, int(st.session_state[t_key]) - 1)
    with nav2:
        if st.button("Next ->", width="stretch"):
            st.session_state[t_key] = min(96, int(st.session_state[t_key]) + 1)
    with nav3:
        st.session_state[t_key] = int(
            st.slider(
                "Timestep",
                min_value=1,
                max_value=96,
                value=int(st.session_state[t_key]),
            )
        )
    with nav4:
        horizon = int(st.number_input("Horizon", min_value=1, max_value=96, value=96, step=1))

    timestep = int(st.session_state[t_key])

    snapshots: dict[str, tuple[dict[str, list[float]], dict[str, list[float]], int]] = {}
    for predictor_name in selected_predictors:
        snapshots[predictor_name] = _compute_snapshot(
            household_id=int(selected_household_id),
            predictor_name=str(predictor_name),
            timestep=timestep,
            horizon=horizon,
            conf_interval_width=conf_interval_width,
        )

    actual_ref = snapshots[selected_predictors[0]][0]
    min_effective_horizon = min(value[2] for value in snapshots.values())

    def _profile_has_data(profile: str) -> bool:
        if _status_key_for_profile(profile) is not None:
            return bool(actual_ref.get(_status_key_for_profile(profile), [])) # type: ignore
        return bool(actual_ref.get(profile, []))

    valid_profiles = [profile for profile in selected_profiles if _profile_has_data(profile)]
    if not valid_profiles:
        st.warning("None of the selected profiles had data for this household.")
        return

    missing_profiles = [profile for profile in selected_profiles if profile not in valid_profiles]
    if missing_profiles:
        st.info(f"Skipped profiles with no data: {', '.join(missing_profiles)}")

    fig, axes = plt.subplots(
        nrows=len(valid_profiles),
        ncols=1,
        figsize=(14, max(4.5, 3.2 * len(valid_profiles))),
        sharex=True,
    )
    if len(valid_profiles) == 1:
        axes = [axes]

    predictor_cmap = plt.get_cmap("tab10")
    predictor_colors = {
        predictor_name: predictor_cmap(index % 10)
        for index, predictor_name in enumerate(selected_predictors)
    }

    for axis, profile_name in zip(axes, valid_profiles):
        if _status_key_for_profile(profile_name) is not None:
            status_values = actual_ref.get(_status_key_for_profile(profile_name), []) # type: ignore
            actual_values = _derive_profile_from_status(status_values, profile_name)
        else:
            actual_values = [float(value) for value in actual_ref.get(profile_name, [])]
        x = np.arange(1, len(actual_values) + 1)
        axis.plot(x, actual_values, color="black", linewidth=1.8, label="actual")

        if show_pv_unavailable_shadow and profile_name == "pv_gen":
            pv_window = getattr(RuntimeConfig, "PV_GENERATION_WINDOW_OBSERVED", None) or getattr(
                RuntimeConfig,
                "PV_GENERATION_WINDOW_ALLOWED",
                None,
            )
            if pv_window:
                pv_start = max(1, min(96, int(pv_window.get("earliest_start", 1))))
                pv_end = max(1, min(96, int(pv_window.get("latest_end", 96))))

                if pv_start > 1:
                    axis.axvspan(1.0, float(pv_start), color="gray", alpha=0.10, label="pv unavailable")
                if pv_end < 96:
                    axis.axvspan(float(pv_end), 96.0, color="gray", alpha=0.10)

        for predictor_name in selected_predictors:
            predicted = snapshots[predictor_name][1]
            if _status_key_for_profile(profile_name) is not None:
                status_values = predicted.get(_status_key_for_profile(profile_name), []) # type: ignore
                predicted_values = _derive_profile_from_status(status_values, profile_name)
            else:
                predicted_values = [float(value) for value in predicted.get(profile_name, [])]
            full_day_pred = _full_day_prediction_series(predicted_values, timestep, min_effective_horizon)

            axis.plot(
                x,
                full_day_pred,
                color=predictor_colors[predictor_name],
                linewidth=1.9,
                linestyle="--",
                label=f"pred ({predictor_name})",
            )

            if predictor_name == "history_avg" and profile_name in {"base_load", "pv_gen"}:
                lb_key = f"{profile_name}_lb"
                ub_key = f"{profile_name}_ub"
                lb = predicted.get(lb_key, [])
                ub = predicted.get(ub_key, [])
                if lb and ub:
                    full_day_lb = _full_day_prediction_series([float(v) for v in lb], timestep, min_effective_horizon)
                    full_day_ub = _full_day_prediction_series([float(v) for v in ub], timestep, min_effective_horizon)
                    axis.fill_between(x, full_day_lb, full_day_ub, color=predictor_colors[predictor_name], alpha=0.12)

        axis.axvline(float(timestep), color="red", linewidth=1.8, linestyle="-", label="current timestep")
        axis.set_title(profile_name)
        axis.set_ylabel("Value")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right", ncols=2)

    axes[-1].set_xlabel("Timestep (1-96)")
    for axis in axes:
        axis.set_xticks(range(4, 97, 4))
        axis.set_xticks(range(1, 97), minor=True)
        axis.tick_params(axis="x", which="major", length=7)
        axis.tick_params(axis="x", which="minor", length=2.5)
    fig.suptitle(
        f"Prediction Explorer | player {selected_household_id}",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    st.pyplot(fig, width="stretch")

    info1, info2, info3 = st.columns(3)
    with info1:
        st.metric("Current timestep", timestep)
    with info2:
        st.metric("Effective horizon", min_effective_horizon)
    with info3:
        metric_profile = valid_profiles[0]
        metric_predictor = selected_predictors[0]
        raw_predicted = snapshots[metric_predictor][1].get(metric_profile, [])
        raw_actual = actual_ref.get(metric_profile, [])
        if _status_key_for_profile(metric_profile) is not None:
            sk = _status_key_for_profile(metric_profile)
            raw_predicted = snapshots[metric_predictor][1].get(sk, []) # type: ignore
            raw_actual = actual_ref.get(sk, []) # type: ignore
        metric_predicted = _derive_profile_from_status(raw_predicted, metric_profile)
        metric_actual = _derive_profile_from_status(raw_actual, metric_profile)
        if metric_predicted:
            first_pred = metric_predicted[0]
            first_actual = metric_actual[timestep - 1] if 0 <= timestep - 1 < len(metric_actual) else math.nan
            first_error = float(first_pred) - float(first_actual)
            st.metric("First-step error", f"{first_error:.4f}")
        else:
            st.metric("First-step error", "n/a")
