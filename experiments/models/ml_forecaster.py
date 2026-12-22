from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd


def _get_random_forest_regressor():

    try:
        return import_module(
            "sklearn.ensemble"
        ).RandomForestRegressor

    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required; "
            "install it with pip install scikit-learn."
        ) from exc


class MLForecaster:
    """
    Random Forest demand forecaster using lagged demand
    and rolling historical statistics.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> None:

        self.model = _get_random_forest_regressor()(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )

        self.feature_columns = [
            "lag_1",
            "lag_2",
            "lag_3",
            "rolling_mean_3",
        ]

    def build_features(
        self,
        demand: pd.Series,
    ) -> pd.DataFrame:
        """
        Construct historical features without accessing
        the current or future target observation.
        """

        frame = pd.DataFrame(
            {"demand": demand.astype(float)}
        )

        frame["lag_1"] = frame["demand"].shift(1)
        frame["lag_2"] = frame["demand"].shift(2)
        frame["lag_3"] = frame["demand"].shift(3)

        frame["rolling_mean_3"] = (
            frame["demand"]
            .shift(1)
            .rolling(3)
            .mean()
        )

        return frame

    def fit(
        self,
        demand: pd.Series,
    ) -> None:
        """
        Fit the forecasting model using historical data.
        """

        frame = self.build_features(demand)
        frame = frame.dropna()

        self.model.fit(
            frame[self.feature_columns],
            frame["demand"],
        )

    def predict(
        self,
        demand: pd.Series,
    ) -> np.ndarray:
        """
        Generate predictions aligned with existing
        historical observations.

        This method is retained for compatibility.
        Use predict_next for genuine future forecasting.
        """

        frame = self.build_features(demand)
        frame = frame.dropna()

        return self.model.predict(
            frame[self.feature_columns]
        )

    def predict_next(
        self,
        history: pd.Series | list[float],
    ) -> float:
        """
        Predict the next unobserved demand value.

        Only observations available before the forecast
        target are used to construct the feature vector.
        """

        history_series = pd.Series(
            history,
            dtype=float,
        )

        if len(history_series) < 3:
            raise ValueError(
                "At least three historical observations "
                "are required for one-step-ahead forecasting."
            )

        recent = history_series.iloc[-3:].to_numpy()

        if not np.isfinite(recent).all():
            raise ValueError(
                "Recent demand observations must be finite."
            )

        features = pd.DataFrame(
            [
                {
                    "lag_1": float(recent[-1]),
                    "lag_2": float(recent[-2]),
                    "lag_3": float(recent[-3]),
                    "rolling_mean_3": float(
                        recent.mean()
                    ),
                }
            ],
            columns=self.feature_columns,
        )

        prediction = self.model.predict(features)

        return float(prediction[0])