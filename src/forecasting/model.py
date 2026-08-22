from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class ForecastModel(ABC):
    """
    Abstract contract for retail forecasting models.

    Every forecasting model in the system must implement:

        fit()
        predict()
        fit_predict()

    The abstraction deliberately operates on pandas Series so that
    forecasting models remain independent of the M5-specific data layer.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Return the human-readable model name.
        """
        raise NotImplementedError

    @abstractmethod
    def fit(self, series: pd.Series) -> "ForecastModel":
        """
        Fit the forecasting model to a historical time series.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, horizon: int) -> pd.Series:
        """
        Generate forecasts for the requested horizon.
        """
        raise NotImplementedError

    def fit_predict(
        self,
        series: pd.Series,
        horizon: int,
    ) -> pd.Series:
        """
        Fit the model and immediately generate forecasts.
        """

        self.fit(series)

        return self.predict(horizon)

    @staticmethod
    def validate_series(series: pd.Series) -> None:
        """
        Validate a forecasting input series.
        """

        if not isinstance(series, pd.Series):
            raise TypeError(
                "Forecasting input must be a pandas Series."
            )

        if series.empty:
            raise ValueError(
                "Forecasting input series cannot be empty."
            )

        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(
                "Forecasting input series must contain numeric values."
            )

        if series.isna().any():
            raise ValueError(
                "Forecasting input series cannot contain missing values."
            )

    @staticmethod
    def validate_horizon(horizon: int) -> None:
        """
        Validate the forecast horizon.
        """

        if not isinstance(horizon, int):
            raise TypeError(
                "Forecast horizon must be an integer."
            )

        if horizon <= 0:
            raise ValueError(
                "Forecast horizon must be greater than zero."
            )