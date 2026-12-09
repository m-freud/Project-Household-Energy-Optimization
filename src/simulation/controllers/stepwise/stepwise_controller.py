from collections.abc import Callable

from src.simulation.scenarios.scenario import Scenario
from src.simulation.controllers.base_controller import BaseController
from src.simulation.household import Household


class StepwiseController(BaseController):
    # BaseController with step function.
    # The step function uses only the current states to only set the controls for the current time step.
    def __init__(self, name: str, step_function: Callable[..., object]):
        super().__init__(name)
        self.step_function = step_function

    def set_controls(self, household: Household, scenario: Scenario | None = None, *args, **kwargs):
        return self.step_function(household, scenario, *args, **kwargs)
