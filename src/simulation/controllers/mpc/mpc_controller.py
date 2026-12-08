import cvxpy as cp
import numpy as np
from collections.abc import Sequence
from typing import cast
from cvxpy.constraints.constraint import Constraint
from src.simulation.scenarios.scenario import Scenario
from src.simulation.controllers.base_controller import BaseController
from src.simulation.household import Household
from src.simulation.controllers.mpc.predictors.base_predictor import BasePredictor
from src.simulation.controllers.mpc.config.device_buffer_config import DeviceBufferConfig


def _ev_state_masks(
    status_profile: Sequence[int] | None,
    home_profile: Sequence[float],
    station_profile: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if status_profile is None:
        home_mask = np.asarray([value > 0 for value in home_profile], dtype=float)
        station_mask = np.asarray([value > 0 for value in station_profile], dtype=float)
        availability = np.maximum(home_mask, station_mask)
        return home_mask, station_mask, 1.0 - availability

    states = np.asarray(status_profile, dtype=float)
    if not np.isin(states, (0, 1, 2, 3)).all():
        raise ValueError("EV status predictions must contain only states 0 through 3")
    home_mask = (states == 0).astype(float)
    station_flags = np.asarray([value > 0 for value in station_profile], dtype=bool)
    station_mask = np.logical_or(states == 3, station_flags).astype(float)
    if np.logical_and(home_mask, station_mask).any():
        raise ValueError("EV cannot be predicted at home and at a charging station")
    return home_mask, station_mask, (states == 1).astype(float)


class MPCController(BaseController):
    def __init__(
        self,
        name: str,
        household: Household,
        predictor: BasePredictor,
        scenario: Scenario|None = None, # explicit scenario optional, household already has one
        horizon: int = 96,
        duration_hours: float = 0.25,
        buffer_config: DeviceBufferConfig | None = None,
    ):
        super().__init__(name)
        self.household = household
        if scenario is None:
            scenario = household.scenario
        self.scenario = scenario
        self.horizon = horizon
        self.predictor = predictor
        self.duration_hours = float(duration_hours)
        self.buffer_config = buffer_config or DeviceBufferConfig.disabled() # can be used to improve hit rates but ideally unused

        self.bess_control_bounds = [-self.household.bess.max_discharge, self.household.bess.max_charge] if self.household.bess else [0,0]
        self.ev1_control_bounds = [0, self.household.ev1.max_charge] if self.household.ev1 else [0,0] # no discharge
        self.ev2_control_bounds = [0, self.household.ev2.max_charge] if self.household.ev2 else [0,0] # no discharge

        self.bess_soc_targets = self.scenario.bess.soc_targets if self.household.bess is not None else {} # type: ignore
        self.ev1_soc_targets = self.scenario.ev1.soc_targets if self.household.ev1 is not None else {} # type: ignore
        self.ev2_soc_targets = self.scenario.ev2.soc_targets if self.household.ev2 is not None else {} # type: ignore

        # Built once and reused every timestep via Parameters (DPP) to avoid
        # repeated compilation overhead.
        self._compiled_horizon: int | None = None
        self._problem: cp.Problem | None = None
        self._params: dict[str, cp.Parameter] = {}
        self._vars: dict[str, cp.Variable | None] = {}


    def _prediction_series(self, predictions: dict, key: str, horizon: int, default: float = 0.0) -> list[float]:
        values = predictions.get(key, [])

        # ensure list type
        if not isinstance(values, list):
            values = [values]

        # convert to float and truncate to horizon
        series = [float(value) for value in values[:horizon]]

        # pad with last value or default if series is shorter than horizon
        if len(series) < horizon:
            fill_value = series[-1] if series else default
            series.extend([float(fill_value)] * (horizon - len(series)))

        return series


    def _tail_mask(self, current_timestep: int, horizon: int) -> np.ndarray:
        """Return 1.0 for real timesteps and 0.0 for synthetic tail slots."""
        active_steps = max(0, min(int(horizon), 96 - int(current_timestep) + 1))
        mask = np.zeros(int(horizon), dtype=float)
        if active_steps > 0:
            mask[:active_steps] = 1.0
        return mask

    def _ensure_compiled_problem(self, planning_horizon: int):
        if self._problem is not None and self._compiled_horizon == planning_horizon:
            # reuse existing problem if possible
            return

        h = int(planning_horizon)
        duration_hours = self.duration_hours

        # Define optimization params, start with global params and variables
        params: dict[str, cp.Parameter] = {
            "base_load": cp.Parameter(h),
            "pv_gen": cp.Parameter(h),
            "buy_price": cp.Parameter(h),
            "sell_price": cp.Parameter(h),
        }
        variables: dict[str, cp.Variable | None] = {}

        grid_import = cp.Variable(h, nonneg=True)
        grid_export = cp.Variable(h, nonneg=True)
        variables["grid_import"] = grid_import
        variables["grid_export"] = grid_export

        net_load_expr = params["base_load"] - params["pv_gen"] # initial net load, we add bess and ev charging load later
        objective = duration_hours * (
            params["buy_price"] @ grid_import - params["sell_price"] @ grid_export
        )

        constraints: list[Constraint] = []

        constraints.append(net_load_expr == grid_import - grid_export) # cover net load with import or export

        if self.household.bess:
            params["bess_soc0"] = cp.Parameter()
            params["bess_charge_limit"] = cp.Parameter(h, nonneg=True)
            params["bess_discharge_limit"] = cp.Parameter(h, nonneg=True)
            params["bess_target_lb"] = cp.Parameter(h + 1)

            # control variables
            bess_power = cp.Variable(h)
            bess_charge = cp.Variable(h, nonneg=True)
            bess_discharge = cp.Variable(h, nonneg=True)
            bess_soc = cp.Variable(h + 1, bounds=[0.0, self.household.bess.capacity])

            variables["bess_power"] = bess_power
            constraints.extend([
                bess_soc[0] == params["bess_soc0"],
                bess_charge <= params["bess_charge_limit"],
                bess_discharge <= params["bess_discharge_limit"],
                bess_power == bess_charge - bess_discharge, # effectively one is always 0 (circular charging is not attractive)
                bess_soc[1:]
                == bess_soc[:-1]
                + self.household.bess.efficiency * bess_charge * duration_hours
                - bess_discharge * duration_hours / self.household.bess.efficiency,
                bess_soc[1:] >= params["bess_target_lb"][1:], # ensure targets are met with target peak function [0 0 0 target 0 0 ...]
            ])
            net_load_expr = net_load_expr + bess_power
        else:
            variables["bess_power"] = None

        if self.household.ev1:
            params["ev1_soc0"] = cp.Parameter()
            params["ev1_effective_max_charge"] = cp.Parameter(h, nonneg=True)  # = raw_max * availability
            params["ev1_home_mask"] = cp.Parameter(h)
            params["ev1_drive_load"] = cp.Parameter(h)
            params["ev1_station_price"] = cp.Parameter(h)
            params["ev1_target_lb"] = cp.Parameter(h + 1)

            ev1_charge = cp.Variable(h, nonneg=True)
            ev1_soc = cp.Variable(h + 1, bounds=[0.0, self.household.ev1.capacity])
            variables["ev1_charge"] = ev1_charge

            constraints.extend([
                ev1_soc[0] == params["ev1_soc0"],
                ev1_charge <= params["ev1_effective_max_charge"],  # DPP: param only, availability folded in
                ev1_soc[1:]
                == ev1_soc[:-1]
                + ev1_charge * duration_hours * self.household.ev1.efficiency
                - params["ev1_drive_load"] * duration_hours / self.household.ev1.efficiency,
                ev1_soc[1:] >= params["ev1_target_lb"][1:], # ensure targets are met with target peak function [0 0 0 target 0 0 ...]
            ])

            net_load_expr = net_load_expr + cp.multiply(params["ev1_home_mask"], ev1_charge)
            objective = objective + cp.sum(
                duration_hours * cp.multiply(params["ev1_station_price"], ev1_charge)
            )
        else:
            variables["ev1_charge"] = None

        if self.household.ev2:
            params["ev2_soc0"] = cp.Parameter()
            params["ev2_effective_max_charge"] = cp.Parameter(h, nonneg=True)  # = raw_max * availability
            params["ev2_home_mask"] = cp.Parameter(h)
            params["ev2_drive_load"] = cp.Parameter(h)
            params["ev2_station_price"] = cp.Parameter(h)
            params["ev2_target_lb"] = cp.Parameter(h + 1)

            ev2_charge = cp.Variable(h, nonneg=True)
            ev2_soc = cp.Variable(h + 1, bounds=[0.0, self.household.ev2.capacity])
            variables["ev2_charge"] = ev2_charge

            constraints.extend([
                ev2_soc[0] == params["ev2_soc0"],
                ev2_charge <= params["ev2_effective_max_charge"],  # DPP: param only, availability folded in
                ev2_soc[1:]
                == ev2_soc[:-1]
                + ev2_charge * duration_hours * self.household.ev2.efficiency
                - params["ev2_drive_load"] * duration_hours / self.household.ev2.efficiency,
                ev2_soc[1:] >= params["ev2_target_lb"][1:], # ensure targets are met with target peak function [0 0 0 target 0 0 ...]
            ])

            net_load_expr = net_load_expr + cp.multiply(params["ev2_home_mask"], ev2_charge)
            objective = objective + cp.sum(
                duration_hours * cp.multiply(params["ev2_station_price"], ev2_charge)
            )
        else:
            variables["ev2_charge"] = None

        constraints[0] = net_load_expr == grid_import - grid_export

        self._compiled_horizon = h
        self._params = params
        self._vars = variables
        self._problem = cp.Problem(cp.Minimize(objective), constraints)

    def _target_lower_bound(
        self,
        targets: dict | None,
        capacity: float,
        current_timestep: int,
        horizon: int,
        time_buffer_steps: int = 0,
        energy_buffer_soc_frct: float = 0.0,
    ) -> np.ndarray:
        lb = np.zeros(horizon + 1, dtype=float)
        if not targets:
            return lb

        time_buffer_steps = max(0, int(time_buffer_steps))
        energy_buffer_soc_frct = max(0.0, float(energy_buffer_soc_frct))
        for deadline, target_soc_frct in sorted(targets.items()):
            # add energy buffer to target
            buffered_target_soc = min(1.0, float(target_soc_frct) + energy_buffer_soc_frct)

            target_soc_kwh = buffered_target_soc * float(capacity)
            deadline_step = int(deadline)

            # add target to lower bound, relative to current timestep
            # add time buffer by extending target to the left
            for offset in range(0, time_buffer_steps + 1):
                buffered_step = deadline_step - offset
                target_index = buffered_step - int(current_timestep) + 1
                if 0 <= target_index <= horizon:
                    lb[target_index] = max(lb[target_index], target_soc_kwh)

        return lb

    def _first_value(self, variable: cp.Variable | None) -> float:
        if variable is None:
            return 0.0
        value = variable[0].value
        if value is None:
            return 0.0
        return float(np.asarray(value).item())

    def _max_charge_fallback_controls(self) -> dict[str, float]:
        """Target-aware fallback when MPC solve is infeasible or fails.

        Only devices with remaining target deficit receive max feasible charging
        for the current step. This avoids blindly max-charging everything.
        """

        def _first_param_value(name: str, default: float = 0.0) -> float:
            param = self._params.get(name)
            if param is None or param.value is None:
                return float(default)
            arr = np.asarray(param.value).reshape(-1)
            if arr.size == 0:
                return float(default)
            return float(arr[0])

        def _needs_charge(target_param_name: str, soc0_param_name: str, tol_kwh: float = 1e-6) -> bool:
            target_param = self._params.get(target_param_name)
            soc0_param = self._params.get(soc0_param_name)
            if target_param is None or soc0_param is None:
                return False
            if target_param.value is None or soc0_param.value is None:
                return False

            target_arr = np.asarray(target_param.value).reshape(-1)
            if target_arr.size <= 1:
                return False

            # Index 0 represents SOC at current step. Charging action now affects
            # indices >= 1, so only consider future lower bounds.
            required_soc_kwh = float(np.max(target_arr[1:]))
            current_soc_kwh = float(np.asarray(soc0_param.value).item())
            return required_soc_kwh > current_soc_kwh + float(tol_kwh)

        bess_power = 0.0
        if _needs_charge("bess_target_lb", "bess_soc0"):
            bess_power = max(0.0, _first_param_value("bess_charge_limit", default=self.bess_control_bounds[1]))

        ev1_power = 0.0
        if _needs_charge("ev1_target_lb", "ev1_soc0"):
            ev1_power = max(0.0, _first_param_value("ev1_effective_max_charge", default=self.ev1_control_bounds[1]))

        ev2_power = 0.0
        if _needs_charge("ev2_target_lb", "ev2_soc0"):
            ev2_power = max(0.0, _first_param_value("ev2_effective_max_charge", default=self.ev2_control_bounds[1]))

        return {
            "bess_power": bess_power,
            "ev1_power": ev1_power,
            "ev2_power": ev2_power,
        }

    def set_controls(self, household: Household):
        # fetch current states
        current_timestep = household.current_timestep
        bess_soc = household.bess_soc
        ev1_soc = household.ev1_soc
        ev2_soc = household.ev2_soc
        base_load = household.base_load
        pv_generation = household.pv_gen
        buy_price = household.buy_price
        sell_price = household.sell_price
        ev1_at_home = household.ev1_at_home
        ev2_at_home = household.ev2_at_home
        ev1_at_charging_station = household.ev1_at_charging_station
        ev2_at_charging_station = household.ev2_at_charging_station
        ev1_load = household.ev1_load
        ev2_load = household.ev2_load

        # set problem horizon
        # constant horizon (-> constant problem shape) means we dont have to recompile the problem every timestep 
        planning_horizon = self.horizon

        # compile problem or reuse uf possible
        self._ensure_compiled_problem(planning_horizon)

        # Forecasts beyond the end of the simulated day cannot affect controls.
        tail_mask = self._tail_mask(current_timestep, planning_horizon)
        active_horizon = int(np.count_nonzero(tail_mask))

        # make predictions
        predictions: dict[str, list] = self.predictor.predict(
            household,
            active_horizon,
        )

        # Prediction index 0 is the current observation needed by MPC. Forecast
        # logging starts at index 1, where horizon 1 means current_timestep + 1.
        # Exclude the synthetic tail beyond the final actual timestep.
        forecast_horizon = max(0, active_horizon - 1)

        # log predictions for later analysis
        for target, values in predictions.items():
            if target not in household.forecast_log:
                household.forecast_log[target] = {}
            for h, value in enumerate(values[1:forecast_horizon + 1], start=1):
                try:
                    household.forecast_log[target][(current_timestep, h)] = float(value)
                except (ValueError, TypeError, KeyError):
                    print(f"invalid target: {target} or value: {value} for household: {household.household_id}")

        # fetch predictions (lists starting at 0 = current timestep) and fill with defaults if missing
        # default padding is only necessary if planning_horizon < horizon, so mostly not used, but we keep it for safety/testing. exception: oracle predictor returns only until t=96
        base_load_profile = self._prediction_series(predictions, "base_load", planning_horizon, default=base_load)
        pv_profile = self._prediction_series(predictions, "pv_gen", planning_horizon, default=pv_generation)
        ev1_load_profile = self._prediction_series(predictions, "ev1_load", planning_horizon, default=ev1_load)
        ev2_load_profile = self._prediction_series(predictions, "ev2_load", planning_horizon, default=ev2_load)
        ev1_home_profile = self._prediction_series(predictions, "ev1_at_home", planning_horizon, default=1.0 if ev1_at_home else 0.0)
        ev2_home_profile = self._prediction_series(predictions, "ev2_at_home", planning_horizon, default=1.0 if ev2_at_home else 0.0)
        ev1_station_profile = self._prediction_series(predictions, "ev1_at_charging_station", planning_horizon, default=1.0 if ev1_at_charging_station else 0.0)
        ev2_station_profile = self._prediction_series(predictions, "ev2_at_charging_station", planning_horizon, default=1.0 if ev2_at_charging_station else 0.0)
        ev1_max_charge_profile = self._prediction_series(predictions, "ev1_max_charge", planning_horizon, default=household.ev1.max_charge if household.ev1 else 0.0)
        ev2_max_charge_profile = self._prediction_series(predictions, "ev2_max_charge", planning_horizon, default=household.ev2.max_charge if household.ev2 else 0.0)
        buy_price_profile = self._prediction_series(predictions, "buy_price", planning_horizon, default=buy_price)
        sell_price_profile = self._prediction_series(predictions, "sell_price", planning_horizon, default=sell_price)
        ev1_buy_price_profile = self._prediction_series(predictions, "ev1_buy_price", planning_horizon, default=buy_price)
        ev2_buy_price_profile = self._prediction_series(predictions, "ev2_buy_price", planning_horizon, default=buy_price)

        # fill/update the params for the compiled problem
        # global params first
        self._params["base_load"].value = np.asarray(base_load_profile, dtype=float)
        self._params["pv_gen"].value = np.asarray(pv_profile, dtype=float)
        self._params["buy_price"].value = np.asarray(buy_price_profile, dtype=float)
        self._params["sell_price"].value = np.asarray(sell_price_profile, dtype=float)

        # device params next
        if household.bess:
            self._params["bess_soc0"].value = float(bess_soc)
            self._params["bess_charge_limit"].value = np.asarray(household.bess.max_charge * tail_mask, dtype=float)
            self._params["bess_discharge_limit"].value = np.asarray(household.bess.max_discharge * tail_mask, dtype=float)
            self._params["bess_target_lb"].value = self._target_lower_bound(
                self.bess_soc_targets,
                household.bess.capacity,
                current_timestep,
                planning_horizon,
                time_buffer_steps=self.buffer_config.bess.time_buffer_steps,
                energy_buffer_soc_frct=self.buffer_config.bess.energy_buffer_soc_frct,
            )

        if household.ev1:
            ev1_status_profile = None
            if "ev1_status" in predictions:
                ev1_status_profile = self._prediction_series(
                    predictions,
                    "ev1_status",
                    planning_horizon,
                    default=household.ev1.status,
                )
            ev1_home_mask, ev1_station_mask, ev1_driving = _ev_state_masks(
                ev1_status_profile,
                ev1_home_profile,
                ev1_station_profile,
            )
            ev1_availability = np.maximum(ev1_home_mask, ev1_station_mask)
            ev1_drive_load = (
                np.asarray(ev1_load_profile, dtype=float) * ev1_driving * tail_mask
            )
            ev1_station_price = np.asarray(ev1_buy_price_profile, dtype=float) * ev1_station_mask
            ev1_profile_max_charge = np.asarray(ev1_max_charge_profile, dtype=float)
            ev1_device_max_charge = float(self.ev1_control_bounds[1])
            # Fold availability into effective_max_charge so the CVXPY constraint is DPP-compliant (param only, no param*param)
            ev1_effective_max_charge = np.minimum(ev1_profile_max_charge, ev1_device_max_charge) * ev1_availability * tail_mask

            self._params["ev1_soc0"].value = float(ev1_soc)
            self._params["ev1_home_mask"].value = ev1_home_mask
            self._params["ev1_effective_max_charge"].value = ev1_effective_max_charge
            self._params["ev1_drive_load"].value = ev1_drive_load
            self._params["ev1_station_price"].value = ev1_station_price
            self._params["ev1_target_lb"].value = self._target_lower_bound(
                self.ev1_soc_targets,
                household.ev1.capacity,
                current_timestep,
                planning_horizon,
                time_buffer_steps=self.buffer_config.ev1.time_buffer_steps,
                energy_buffer_soc_frct=self.buffer_config.ev1.energy_buffer_soc_frct,
            )

        if household.ev2:
            ev2_status_profile = None
            if "ev2_status" in predictions:
                ev2_status_profile = self._prediction_series(
                    predictions,
                    "ev2_status",
                    planning_horizon,
                    default=household.ev2.status,
                )
            ev2_home_mask, ev2_station_mask, ev2_driving = _ev_state_masks(
                ev2_status_profile,
                ev2_home_profile,
                ev2_station_profile,
            )
            ev2_availability = np.maximum(ev2_home_mask, ev2_station_mask)
            ev2_drive_load = (
                np.asarray(ev2_load_profile, dtype=float) * ev2_driving * tail_mask
            )
            ev2_station_price = np.asarray(ev2_buy_price_profile, dtype=float) * ev2_station_mask
            ev2_profile_max_charge = np.asarray(ev2_max_charge_profile, dtype=float)
            ev2_device_max_charge = float(self.ev2_control_bounds[1])
            # Fold availability into effective_max_charge so the CVXPY constraint is DPP-compliant (param only, no param*param)
            ev2_effective_max_charge = np.minimum(ev2_profile_max_charge, ev2_device_max_charge) * ev2_availability * tail_mask

            self._params["ev2_soc0"].value = float(ev2_soc)
            self._params["ev2_home_mask"].value = ev2_home_mask
            self._params["ev2_effective_max_charge"].value = ev2_effective_max_charge
            self._params["ev2_drive_load"].value = ev2_drive_load
            self._params["ev2_station_price"].value = ev2_station_price
            self._params["ev2_target_lb"].value = self._target_lower_bound(
                self.ev2_soc_targets,
                household.ev2.capacity,
                current_timestep,
                planning_horizon,
                time_buffer_steps=self.buffer_config.ev2.time_buffer_steps,
                energy_buffer_soc_frct=self.buffer_config.ev2.energy_buffer_soc_frct,
            )

        problem = cast(cp.Problem, self._problem)

        try:
            problem.solve(solver=cp.CLARABEL, warm_start=True, verbose=False)
        except Exception: # rare
            problem.solve(solver=cp.SCS, warm_start=True, verbose=False)

        if problem.status not in {"optimal", "optimal_inaccurate"}:
            # if target is not reachable, apply max charge to at least come as close as possible
            return self._max_charge_fallback_controls()

        bess_power = self._vars.get("bess_power")
        ev1_charge = self._vars.get("ev1_charge")
        ev2_charge = self._vars.get("ev2_charge")

        return {
            "bess_power": self._first_value(bess_power),
            "ev1_power": self._first_value(ev1_charge),
            "ev2_power": self._first_value(ev2_charge),
        }
