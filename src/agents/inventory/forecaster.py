from __future__ import annotations

import pandas as pd

from src.agents.inventory.models import InventorySnapshot
from src.forecasting.service import ForecastingService


class InventoryForecastAdapter:
    """
    Integration layer between the forecasting service and the
    inventory management domain.

    The adapter does not implement forecasting logic. It delegates
    demand forecasting to ForecastingService and converts the
    resulting forecast into an InventorySnapshot suitable for the
    inventory agent.

    This keeps forecasting concerns separate from inventory
    decision-making concerns.
    """

    def __init__(
        self,
        forecasting_service: ForecastingService,
    ) -> None:
        """
        Initialise the inventory forecasting adapter.

        Parameters
        ----------
        forecasting_service:
            Existing forecasting application service.
        """

        if not isinstance(
            forecasting_service,
            ForecastingService,
        ):
            raise TypeError(
                "forecasting_service must be a ForecastingService."
            )

        self.forecasting_service = forecasting_service

    def build_snapshot(
        self,
        df: pd.DataFrame,
        sku: str,
        current_stock: float,
        lead_time_days: int,
        safety_stock: float,
        reorder_point: float,
        horizon: int,
        methods: list[str] | None = None,
        metric: str = "mae",
        sales_column: str = "sales",
    ) -> InventorySnapshot:
        """
        Generate a demand forecast and construct an inventory snapshot.

        The forecast demand is calculated as the total predicted demand
        over the requested planning horizon.

        Parameters
        ----------
        df:
            Historical sales data.

        sku:
            Stock-keeping unit identifier.

        current_stock:
            Current available inventory quantity.

        lead_time_days:
            Expected replenishment lead time.

        safety_stock:
            Required inventory buffer.

        reorder_point:
            Inventory level at which replenishment should normally
            begin.

        horizon:
            Number of future observations to forecast.

        methods:
            Forecasting methods to compare.

        metric:
            Metric used to select the best forecasting method.

        sales_column:
            Name of the sales column.

        Returns
        -------
        InventorySnapshot
            Inventory state containing forecast demand.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "df must be a pandas DataFrame."
            )

        if not isinstance(sku, str):
            raise TypeError(
                "sku must be a string."
            )

        if not sku.strip():
            raise ValueError(
                "sku cannot be empty."
            )

        if not isinstance(current_stock, (int, float)):
            raise TypeError(
                "current_stock must be numeric."
            )

        if not isinstance(lead_time_days, int):
            raise TypeError(
                "lead_time_days must be an integer."
            )

        if not isinstance(safety_stock, (int, float)):
            raise TypeError(
                "safety_stock must be numeric."
            )

        if not isinstance(reorder_point, (int, float)):
            raise TypeError(
                "reorder_point must be numeric."
            )

        if not isinstance(horizon, int):
            raise TypeError(
                "horizon must be an integer."
            )

        if horizon <= 0:
            raise ValueError(
                "horizon must be greater than zero."
            )

        result = self.forecasting_service.forecast(
            df=df,
            horizon=horizon,
            methods=methods,
            metric=metric,
            sales_column=sales_column,
        )

        forecast_demand = float(
            result.predictions.sum()
        )

        return InventorySnapshot(
            sku=sku,
            current_stock=float(current_stock),
            forecast_demand=forecast_demand,
            lead_time_days=lead_time_days,
            safety_stock=float(safety_stock),
            reorder_point=float(reorder_point),
        )