from src.simulation.devices.bess import BESS
from src.simulation.devices.ev import EV
from src.simulation.devices.pv import PV
from src.simulation.scenarios.scenario import Scenario, default_scenario

TARGET_TOLERANCE_KWH = 1e-3


class Household:
    '''
    Represents a household with various energy components and their states.
    '''
    def __init__(
            self,
            household_id: int|None = 1,
            start_time=1,
            scenario: Scenario|None = default_scenario,
            pv:PV|None=None,
            bess:BESS|None=None,
            ev1:EV|None=None,
            ev2:EV|None=None,
            base_cost=0.0
            ):
        
        # timing info
        self.current_timestep = start_time  # start time of the simulation for this household
        self.household_id = household_id
        self.base_load_profile_date: str | None = None
        self.base_load_source_household_id: str | None = None
        self.pv_profile_date: str | None = None
        self.ev1_profile_date: str | None = None
        self.ev2_profile_date: str | None = None
        self.ev1_work_day: bool | None = None
        self.ev2_work_day: bool | None = None
        self.ev1_veh_id: str | None = None
        self.ev2_veh_id: str | None = None

        # you can create empty or full
        self.scenario = scenario
        self.pv = pv
        self.bess = bess
        self.ev1 = ev1
        self.ev2 = ev2

        # current states. states and profiles are populated by Simulation
        self.base_load = 0.0  # current base load
        self.buy_price = 0.0  # current buy price for electricity
        self.sell_price = 0.0  # current sell price for electricity
        self.base_cost = base_cost  # fixed cost per day

        # future profiles are lists
        self.buy_price_day_profile = []  # store buy price profile for the day
        self.sell_price_day_profile = []  # store sell price profile for the day

        self.ev1_station_buy_price = 0.0  # constant buy price at charging station for ev1
        self.ev2_station_buy_price = 0.0  # constant buy price at charging station for ev2

        self.oracle_profiles: dict[str, list] = {} # full day profiles -> future values
        
        # histories are 1-based dicts
        self.history = { # histories from start_time to now
            "base_load": {},            
            "pv_gen": {},
            "bess_soc": {},
            "bess_soc_fraction": {},
            "buy_price": {},
            "sell_price": {},
            "net_load": {},
            "net_cost": {},
            "ev1_soc": {},
            "ev2_soc": {},
            "ev1_at_home": {},
            "ev2_at_home": {},
            "ev1_at_charging_station": {},
            "ev2_at_charging_station": {},
            "ev1_status": {},
            "ev2_status": {},
            "ev1_load": {},
            "ev2_load": {},
            "ev1_power": {},
            "ev2_power": {},
            "bess_power": {},
            "total_generation": {},
            "total_consumption": {},
            "total_cost": {}
        }

        self.forecast_log = {
            "base_load": {},
            "pv_gen": {},
            "ev1_status": {},
            "ev2_status": {},
            "ev1_at_home": {},
            "ev2_at_home": {},
            "ev1_at_charging_station": {},
            "ev2_at_charging_station": {},
            "ev1_load": {},
            "ev2_load": {},
            "ev1_buy_price": {},
            "ev2_buy_price": {},
            "ev1_max_charge": {},
            "ev2_max_charge": {},
            "buy_price": {},
            "sell_price": {},
        }

        self.controls = {
            "bess_power": 0.0,
            "ev1_power": 0.0,
            "ev2_power": 0.0
        }


    def apply_controls(self, controls, duration_hours=0.25):
        if controls is not None:
            self.controls = controls
        else:
            raise ValueError("Controls cannot be None. Please provide a valid controls dictionary.")

        # apply controls to controllable participants
        if self.bess and "bess_power" in controls:
            power = self.controls["bess_power"]
            if power > 0:
                self.bess.charge(power, duration_hours)
            elif power < 0:
                self.bess.discharge(-power, duration_hours)

        if self.ev1 and "ev1_power" in controls:
            if self.ev1.status in (EV.STATE_AT_HOME, EV.STATE_AT_CHARGING_STATION):
                power = self.controls["ev1_power"]
                if power > 0:
                    self.ev1.charge(power, duration_hours)
                # EVs cannot discharge to the grid in this model

        if self.ev2 and "ev2_power" in controls:
            if self.ev2.status in (EV.STATE_AT_HOME, EV.STATE_AT_CHARGING_STATION):
                power = self.controls["ev2_power"]
                if power > 0:
                    self.ev2.charge(power, duration_hours)
                # EVs cannot discharge to the grid in this model

        for ev in [self.ev1, self.ev2]:
            if ev and ev.status == 1:
                # apply driving load (load = 0 when idle)
                ev.take_load(ev.load, duration_hours)


    def update_history(self):
        '''
        logs current states to history for current timestep
        '''
        # base load
        self.history["base_load"][self.current_timestep] = self.base_load
        self.history["buy_price"][self.current_timestep] = self.buy_price
        self.history["sell_price"][self.current_timestep] = self.sell_price

        # PV
        if self.pv:
            self.history["pv_gen"][self.current_timestep] = self.pv.generation
        else:
            self.history["pv_gen"][self.current_timestep] = 0.0

        # BESS
        if self.bess:
            self.history["bess_soc"][self.current_timestep] = self.bess.soc
            self.history["bess_soc_fraction"][self.current_timestep] = self.bess.soc_fraction
        else:
            self.history["bess_soc"][self.current_timestep] = 0.0
            self.history["bess_soc_fraction"][self.current_timestep] = 0.0

        # EV1
        if self.ev1:
            self.history["ev1_soc"][self.current_timestep] = self.ev1.soc
            self.history["ev1_load"][self.current_timestep] = self.ev1.load
            self.history["ev1_at_home"][self.current_timestep] = int(self.ev1.at_home)
            self.history["ev1_at_charging_station"][self.current_timestep] = int(self.ev1.at_charging_station)
            self.history["ev1_status"][self.current_timestep] = int(self.ev1.status)
        else:
            self.history["ev1_soc"][self.current_timestep] = 0.0
            self.history["ev1_load"][self.current_timestep] = 0.0
            self.history["ev1_at_home"][self.current_timestep] = 0
            self.history["ev1_at_charging_station"][self.current_timestep] = 0
            self.history["ev1_status"][self.current_timestep] = 0

        # EV2
        if self.ev2:
            self.history["ev2_soc"][self.current_timestep] = self.ev2.soc
            self.history["ev2_load"][self.current_timestep] = self.ev2.load
            self.history["ev2_at_home"][self.current_timestep] = int(self.ev2.at_home)
            self.history["ev2_at_charging_station"][self.current_timestep] = int(self.ev2.at_charging_station)
            self.history["ev2_status"][self.current_timestep] = int(self.ev2.status)
        else:
            self.history["ev2_soc"][self.current_timestep] = 0.0
            self.history["ev2_load"][self.current_timestep] = 0.0
            self.history["ev2_at_home"][self.current_timestep] = 0
            self.history["ev2_at_charging_station"][self.current_timestep] = 0
            self.history["ev2_status"][self.current_timestep] = 0

        # controls
        for control_key in self.controls:
            self.history[control_key][self.current_timestep] = self.controls[control_key]

        # net load and cost
        self.history["net_cost"][self.current_timestep] = self.net_cost
        self.history["net_load"][self.current_timestep] = self.net_load

        # totals
        self.history["total_generation"][self.current_timestep] = self.total_generation
        self.history["total_consumption"][self.current_timestep] = self.total_consumption
        self.history["total_cost"][self.current_timestep] = self.total_cost


    def _target_at_final_deadline(self, device_name: str) -> tuple[int | None, float | None]:
        if self.scenario is None:
            return None, None

        device_scenario = getattr(self.scenario, device_name, None)
        if device_scenario is None or not device_scenario.soc_targets:
            return None, None

        deadline = max(device_scenario.soc_targets.keys())
        target_soc = device_scenario.soc_targets.get(deadline)
        return deadline, target_soc


    def soc_at_deadline(self, device_name: str) -> float | None:
        deadline, _ = self._target_at_final_deadline(device_name)
        if deadline is None:
            return None
        return self.history.get(f"{device_name}_soc", {}).get(deadline)


    def has_met_final_target(self, device_name: str) -> bool:
        deadline, target_soc = self._target_at_final_deadline(device_name)
        if deadline is None or target_soc is None:
            return True

        device = getattr(self, device_name, None)
        if device is None:
            return True

        soc_at_deadline = self.soc_at_deadline(device_name)
        if soc_at_deadline is None:
            return False

        target_soc_kwh = target_soc * device.capacity if target_soc <= 1.0 else target_soc
        return soc_at_deadline + TARGET_TOLERANCE_KWH >= target_soc_kwh


    def has_met_all_targets(self, device_name: str) -> bool:
        if self.scenario is None:
            return True

        device = getattr(self, device_name, None)
        if device is None:
            return True

        device_scenario = getattr(self.scenario, device_name, None)
        if device_scenario is None or not device_scenario.soc_targets:
            return True

        soc_history = self.history.get(f"{device_name}_soc", {})
        for deadline, target_soc in device_scenario.soc_targets.items():
            soc_at_deadline = soc_history.get(deadline)
            if soc_at_deadline is None:
                return False

            target_soc_kwh = target_soc * device.capacity if target_soc <= 1.0 else target_soc
            if soc_at_deadline + TARGET_TOLERANCE_KWH < target_soc_kwh:
                return False

        return True


    @property
    def has_pv(self):
        return self.pv is not None

    @property
    def has_bess(self):
        return self.bess is not None
    
    @property
    def pv_gen(self):
        return self.pv.generation if self.pv else 0.0

    @property
    def bess_soc(self):
        return self.bess.soc if self.bess else 0.0

    @property
    def ev1_soc(self):
        return self.ev1.soc if self.ev1 else 0.0

    @property
    def ev2_soc(self):
        return self.ev2.soc if self.ev2 else 0.0
    
    @property
    def ev1_at_home(self):
        return self.ev1.at_home if self.ev1 else False
    
    @property
    def ev2_at_home(self):
        return self.ev2.at_home if self.ev2 else False
    
    @property
    def ev1_at_charging_station(self):
        return self.ev1.at_charging_station if self.ev1 else False
    
    @property
    def ev2_at_charging_station(self):
        return self.ev2.at_charging_station if self.ev2 else False

    @property
    def ev1_load(self): # TODO ambiguous. i assume this is the charging load at household, not at station?
        return self.controls.get("ev1_power", 0.0) if self.ev1 and self.ev1.at_home else 0.0

    @property
    def ev2_load(self):
        return self.controls.get("ev2_power", 0.0) if self.ev2 and self.ev2.at_home else 0.0

    @property
    def ev1_default_drive_load(self):
        if not self.ev1:
            return 0.0
        return float(getattr(self.ev1, "default_drive_load", 0.0))

    @property
    def ev2_default_drive_load(self):
        if not self.ev2:
            return 0.0
        return float(getattr(self.ev2, "default_drive_load", 0.0))

    @property
    def ev1_max_home_charge(self):
        if not self.ev1:
            return 0.0
        return float(getattr(self.ev1, "max_home_charge", 0.0))

    @property
    def ev2_max_home_charge(self):
        if not self.ev2:
            return 0.0
        return float(getattr(self.ev2, "max_home_charge", 0.0))

    @property
    def ev1_max_station_charge(self):
        if not self.ev1:
            return 0.0
        return float(getattr(self.ev1, "max_station_charge", 0.0))

    @property
    def ev2_max_station_charge(self):
        if not self.ev2:
            return 0.0
        return float(getattr(self.ev2, "max_station_charge", 0.0))

    @property
    def net_cost(self):
        if self.net_load > 0:
            grid_cost = self.net_load * self.buy_price
        else:
            grid_cost = self.net_load * self.sell_price

        # Charging-station EV charging should affect cost but not household net load.
        ev1_station_cost = 0.0
        if self.ev1 and self.ev1.status == EV.STATE_AT_CHARGING_STATION:
            ev1_station_power = max(0.0, self.controls.get("ev1_power", 0.0))
            ev1_station_cost = ev1_station_power * self.ev1.buy_price

        ev2_station_cost = 0.0
        if self.ev2 and self.ev2.status == EV.STATE_AT_CHARGING_STATION:
            ev2_station_power = max(0.0, self.controls.get("ev2_power", 0.0))
            ev2_station_cost = ev2_station_power * self.ev2.buy_price

        return grid_cost + ev1_station_cost + ev2_station_cost

    @property
    def net_load(self):
        base_load = self.base_load if self.base_load else 0.0
        pv_generation = self.pv_gen
        bess_load = self.controls.get("bess_power", 0.0) if self.bess else 0.0
        ev1_load = self.controls.get("ev1_power", 0.0) if self.ev1 and self.ev1.status == EV.STATE_AT_HOME else 0.0
        ev2_load = self.controls.get("ev2_power", 0.0) if self.ev2 and self.ev2.status == EV.STATE_AT_HOME else 0.0
        return base_load + bess_load + ev1_load + ev2_load - pv_generation

    @property
    def total_generation(self):
        return sum(self.history["pv_gen"].values()) * 0.25 if self.pv else 0.0

    @property
    def total_consumption(self):
        return sum(self.history["net_load"].values()) * 0.25

    @property
    def total_cost(self):
        return sum(self.history["net_cost"].values()) * 0.25 + self.base_cost

    @property
    def ev1_state_transitions(self):
        return {
            "start1": next((t for t, at_home in self.history["ev1_at_home"].items() if at_home < 1), None), # first non-home
            "end1": next((t-1 for t, at_station in self.history["ev1_at_charging_station"].items() if at_station > 0), None), # last before station (first at station - 1)
            "start2": next((t for t, at_station in self.history["ev1_at_charging_station"].items() if at_station < 1 and any(self.history["ev1_at_charging_station"].values())), None), # first non-station after station,
            "end2": next((t-1 for t, at_home in self.history["ev1_at_home"].items() if at_home > 0 and any(self.history["ev1_at_charging_station"].values())), None) # last before home(first at home after station -1)
        }

    @property
    def ev2_state_transitions(self):
        return {
            "start1": next((t for t, at_home in self.history["ev2_at_home"].items() if at_home < 1), None), # first non-home
            "end1": next((t-1 for t, at_station in self.history["ev2_at_charging_station"].items() if at_station > 0), None), # last before station (first at station - 1)
            "start2": next((t for t, at_station in self.history["ev2_at_charging_station"].items() if at_station < 1 and any(self.history["ev2_at_charging_station"].values())), None), # first non-station after station,
            "end2": next((t-1 for t, at_home in self.history["ev2_at_home"].items() if at_home > 0 and any(self.history["ev2_at_charging_station"].values())), None) # last before home(first at home after station -1)
        }
