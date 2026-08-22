from __future__ import annotations

from typing import Iterable

import pandas as pd  # type: ignore


class BaselineForecaster:
    """
    Deterministic baseline forecasting methods for retail demand.

    These models provide benchmark forecasts against which more
    sophisticated forecasting approaches can later be evaluated.
    """

    def naive(
        self,
        sales: Iterable[float],
        horizon: int = 1,
    ) -> list[float]:
        """
        Forecast future demand using the most recent observation.
        """

        values = list(sales)

        if not values:
            raise ValueError("Sales history cannot be empty.")

        if horizon <= 0:
            raise ValueError("Horizon must be positive.")

        last_value = float(values[-1])

        return [last_value] * horizon

    def seasonal_naive(
        self,
        sales: Iterable[float],
        horizon: int = 1,
        season_length: int = 7,
    ) -> list[float]:
        """
        Forecast using the most recent complete seasonal cycle.

        For daily retail data, season_length=7 represents weekly
        seasonality.
        """

        values = list(sales)

        if not values:
            raise ValueError("Sales history cannot be empty.")

        if horizon <= 0:
            raise ValueError("Horizon must be positive.")

        if season_length <= 0:
            raise ValueError(
                "Season length must be positive."
            )

        if len(values) < season_length:
            raise ValueError(
                "Sales history is shorter than the season length."
            )

        seasonal_values = [
            float(value)
            for value in values[-season_length:]
        ]

        return [
            seasonal_values[index % season_length]
            for index in range(horizon)
        ]

    def moving_average(
        self,
        sales: Iterable[float],
        horizon: int = 1,
        window: int = 7,
    ) -> list[float]:
        """
        Forecast future demand using the mean of the most recent
        observations.
        """

        values = list(sales)

        if not values:
            raise ValueError("Sales history cannot be empty.")

        if horizon <= 0:
            raise ValueError("Horizon must be positive.")

        if window <= 0:
            raise ValueError(
                "Moving-average window must be positive."
            )

        if len(values) < window:
            raise ValueError(
                "Sales history is shorter than the moving-average window."
            )

        recent_values = values[-window:]

        mean_value = sum(
            float(value)
            for value in recent_values
        ) / window

        return [mean_value] * horizon

    def forecast_series(
        self,
        df: pd.DataFrame,
        horizon: int = 1,
        method: str = "seasonal_naive",
        sales_column: str = "sales",
    ) -> list[float]:
        """
        Forecast a single chronological sales series.
        """

        if sales_column not in df.columns:
            raise KeyError(
                f"Column not found: {sales_column}"
            )

        if "date" in df.columns:
            ordered = df.sort_values("date")
        else:
            ordered = df.copy()

        sales = ordered[sales_column].tolist()

        if method == "naive":
            return self.naive(
                sales,
                horizon=horizon,
            )

        if method == "seasonal_naive":
            return self.seasonal_naive(
                sales,
                horizon=horizon,
                season_length=7,
            )

        if method == "moving_average":
            return self.moving_average(
                sales,
                horizon=horizon,
                window=7,
            )

        raise ValueError(
            f"Unknown forecasting method: {method}"
        )