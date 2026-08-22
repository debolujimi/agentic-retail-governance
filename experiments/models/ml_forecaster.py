from __future__ import annotations

import numpy as np
import pandas as pd
from importlib import import_module


def _get_random_forest_regressor():
    try:
        return import_module("sklearn.ensemble").RandomForestRegressor
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required; install it with `pip install scikit-learn`."
        ) from exc


class MLForecaster:
    """
    Machine-learning demand forecaster.

    The model uses lagged demand and rolling statistics
    as explanatory features.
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

        frame = pd.DataFrame(
            {
                "demand": demand.astype(float)
            }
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

        frame = self.build_features(
            demand
        )

        frame = frame.dropna()

        self.model.fit(
            frame[self.feature_columns],
            frame["demand"],
        )

    def predict(
        self,
        demand: pd.Series,
    ) -> np.ndarray:

        frame = self.build_features(
            demand
        )

        frame = frame.dropna()

        return self.model.predict(
            frame[self.feature_columns]
        )