
from __future__ import annotations

from typing import Generic

from src.simulation.household import Household
from src.simulation.controllers.mpc.predictors.base_predictor import BasePredictor
from src.simulation.controllers.mpc.predictors.ml.single_step.helpers import (
    predict_ev_status,
    predict_pooled_ev_status,
    predict_base_load,
    predict_pv_gen,
)
from src.simulation.controllers.mpc.predictors.shared import (
    predict_ev_load,
    predict_ev_max_charge,
    predict_ev_buy_price,
    predict_buy_price_home,
    predict_sell_price_home,
)

from src.simulation.controllers.mpc.predictors.ml.model_interface import (
    TRegressor,
    TClassifier,
)


class SingleStepMLPredictor(BasePredictor, Generic[TRegressor, TClassifier]):
    #TODO conf intervals if needed
    def __init__(
        self,
        *,
        base_load_model: TRegressor | None = None,
        pv_gen_model: TRegressor | None = None,
        ev_status_model: TClassifier | None = None,
        ev_station_model: TClassifier | None = None,
        ev1_status_model: TClassifier | None = None,
        ev2_status_model: TClassifier | None = None,
    ):
        self.base_load_model = base_load_model
        self.pv_gen_model = pv_gen_model
        self.ev_status_model = ev_status_model
        self.ev_station_model = ev_station_model
        self.ev1_status_model = ev1_status_model
        self.ev2_status_model = ev2_status_model

    def predict_ev_status(self, household: Household, horizon: int, ev_key: str|None = None) -> dict[str, list[int]]:
        if self.ev_status_model is not None:
            return predict_pooled_ev_status(
                status_model=self.ev_status_model,
                station_model=self.ev_station_model,
                household=household,
                horizon=horizon,
                ev_key=ev_key,
            )
        if self.ev1_status_model is None and self.ev2_status_model is None:
            return {
                "ev1_at_home": [0] * horizon,
                "ev1_at_charging_station": [0] * horizon,
                "ev2_at_home": [0] * horizon,
                "ev2_at_charging_station": [0] * horizon,
            }
        
        return predict_ev_status(
            model_ev1=self.ev1_status_model,
            model_ev2=self.ev2_status_model,
            household=household,
            horizon=horizon,
            ev_key=ev_key,
        )

    def predict_base_load(self, household: Household, horizon: int, ev_status_pred: dict[str, list[int]]) -> dict[str, list[float]]:
        if self.base_load_model is None:
            return {
                "base_load": [0.0] * horizon,
                "base_load_lb": [0.0] * horizon,
                "base_load_ub": [0.0] * horizon,
            }
        
        return predict_base_load(
            model=self.base_load_model,
            household=household,
            horizon=horizon,
        )

    def predict_pv_gen(self, household: Household, horizon: int) -> dict[str, list[float]]:
        if not household.has_pv or self.pv_gen_model is None:
            return {
                "pv_gen": [0.0] * horizon,
                "pv_gen_lb": [0.0] * horizon,
                "pv_gen_ub": [0.0] * horizon,
            }
        
        return predict_pv_gen(
            model=self.pv_gen_model,
            household=household,
            horizon=horizon,
        )


    def predict(self, household: Household, horizon: int) -> dict:
        # use models to predict each metric
        prediction: dict[str, list] = {}

        ev_status = self.predict_ev_status(household, horizon)
        base_load = self.predict_base_load(household, horizon, ev_status_pred=ev_status)
        pv_gen = self.predict_pv_gen(
            household=household,
            horizon=horizon,
            )
        
        ev_load = predict_ev_load(household, horizon, ev_status)
        buy_price = predict_buy_price_home(household, horizon)
        sell_price = predict_sell_price_home(household, horizon)
        grid_prices = {
            "buy_price": buy_price["buy_price"],
            "sell_price": sell_price["sell_price"],
        }
        ev_buy_price = predict_ev_buy_price(household, horizon, ev_status, grid_prices=grid_prices)
        ev_max_charge = predict_ev_max_charge(household, horizon, ev_status)


        prediction.update(base_load)
        prediction.update(pv_gen)
        prediction.update(ev_status) # int

        prediction.update(ev_load)
        prediction.update(ev_buy_price)
        prediction.update(ev_max_charge)

        prediction.update(buy_price)
        prediction.update(sell_price)
        
        return prediction
