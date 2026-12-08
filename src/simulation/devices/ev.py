
class EV:
    STATE_AT_HOME = 0
    STATE_DRIVING = 1
    STATE_IDLE = 2
    STATE_AT_CHARGING_STATION = 3
    VALID_STATES = frozenset(range(4))

    def __init__(
            self,
            capacity,
            max_charge,
            max_discharge,
            efficiency,
            soc=0.0,
            load=0.0,
            at_home=False,
            at_charging_station=False,
            name="ev",
            status=None):
        self.capacity = capacity  # in kWh
        self.max_charge = max_charge  # in kW (per hour) # charge limit for device
        self.charge_slowest = max_charge  # conservative planning charge rate (home/station worst case)
        self.max_discharge = max_discharge  # in kW (per hour)
        self.efficiency = efficiency  # as a decimal
        self._soc = soc  # state of charge in kWh
        self.load = load  # current load in kW
        if at_home and at_charging_station:
            raise ValueError("An EV cannot be at home and at a charging station")
        self.status = (
            int(status)
            if status is not None
            else (
                self.STATE_AT_HOME
                if at_home
                else self.STATE_AT_CHARGING_STATION
                if at_charging_station
                else self.STATE_IDLE
            )
        )
        self.buy_price = 0.0  # current (white) power price for charging
        self.name = name
        self.default_drive_load = 0.0  # default load when driving (kW), used for prediction when no history is available
        self.max_home_charge = 0.0  # max charging power at home (kW)
        self.max_station_charge = 0.0  # max charging power at public station (kW)

    @property
    def status(self) -> int:
        return self._status

    @status.setter
    def status(self, value: int) -> None:
        status = int(value)
        if status != value or status not in self.VALID_STATES:
            raise ValueError(f"Invalid EV state: {value}")
        self._status = status

    @property
    def at_home(self) -> bool:
        return self.status == self.STATE_AT_HOME

    @property
    def at_charging_station(self) -> bool:
        return self.status == self.STATE_AT_CHARGING_STATION


    def charge(self, power, duration_hours):
        charge_power = min(power, self.max_charge)
        energy_added = charge_power * duration_hours * self.efficiency
        self.soc = min(self.capacity, self.soc + energy_added)

        return energy_added
    

    def take_load(self, power, duration_hours):
        discharge_power = min(power, self.max_discharge)
        energy_removed = discharge_power * duration_hours / self.efficiency
        self.soc = max(0, self.soc - energy_removed)

        return energy_removed
    
    @property
    def soc(self):
        return float(self._soc)

    @soc.setter
    def soc(self, value):
        self._soc = max(0, min(value, self.capacity))
        
    @property
    def soc_fraction(self):
        return self.soc / self.capacity
