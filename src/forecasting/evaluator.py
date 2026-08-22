from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ForecastEvaluator:
    """
    Evaluates forecast accuracy using standard retail forecasting metrics.

    Metrics:
        MAE  - Mean Absolute Error
        RMSE - Root Mean Squared Error
        MAPE - Mean Absolute Percentage Error
        WAPE - Weighted Absolute Percentage Error
    """

    def mae(
        self,
        actual: pd.Series,
        predicted: pd.Series,
    ) -> float:
        """
        Calculate Mean Absolute Error.
        """

        actual_array = np.asarray(actual, dtype=float)
        predicted_array = np.asarray(predicted, dtype=float)

        self._validate_inputs(actual_array, predicted_array)

        return float(
            np.mean(
                np.abs(actual_array - predicted_array)
            )
        )

    def rmse(
        self,
        actual: pd.Series,
        predicted: pd.Series,
    ) -> float:
        """
        Calculate Root Mean Squared Error.
        """

        actual_array = np.asarray(actual, dtype=float)
        predicted_array = np.asarray(predicted, dtype=float)

        self._validate_inputs(actual_array, predicted_array)

        return float(
            np.sqrt(
                np.mean(
                    (actual_array - predicted_array) ** 2
                )
            )
        )

    def mape(
        self,
        actual: pd.Series,
        predicted: pd.Series,
    ) -> float:
        """
        Calculate Mean Absolute Percentage Error.

        Observations with zero actual demand are excluded because
        percentage error is undefined for zero denominators.
        """

        actual_array = np.asarray(actual, dtype=float)
        predicted_array = np.asarray(predicted, dtype=float)

        self._validate_inputs(actual_array, predicted_array)

        non_zero = actual_array != 0

        if not np.any(non_zero):
            return 0.0

        return float(
            np.mean(
                np.abs(
                    (
                        actual_array[non_zero]
                        - predicted_array[non_zero]
                    )
                    / actual_array[non_zero]
                )
            )
            * 100
        )

    def wape(
        self,
        actual: pd.Series,
        predicted: pd.Series,
    ) -> float:
        """
        Calculate Weighted Absolute Percentage Error.

        WAPE = sum(|actual - predicted|) / sum(|actual|) * 100
        """

        actual_array = np.asarray(actual, dtype=float)
        predicted_array = np.asarray(predicted, dtype=float)

        self._validate_inputs(actual_array, predicted_array)

        denominator = np.sum(np.abs(actual_array))

        if denominator == 0:
            return 0.0

        return float(
            np.sum(
                np.abs(
                    actual_array - predicted_array
                )
            )
            / denominator
            * 100
        )

    def evaluate(
        self,
        actual: pd.Series,
        predicted: pd.Series,
    ) -> dict[str, float]:
        """
        Calculate all supported forecast accuracy metrics.
        """

        return {
            "mae": self.mae(actual, predicted),
            "rmse": self.rmse(actual, predicted),
            "mape": self.mape(actual, predicted),
            "wape": self.wape(actual, predicted),
        }

    @staticmethod
    def _validate_inputs(
        actual: np.ndarray,
        predicted: np.ndarray,
    ) -> None:
        """
        Validate forecast evaluation inputs.
        """

        if actual.shape != predicted.shape:
            raise ValueError(
                "Actual and predicted values must have the same shape."
            )

        if actual.ndim != 1:
            raise ValueError(
                "Actual and predicted values must be one-dimensional."
            )

        if not np.all(np.isfinite(actual)):
            raise ValueError(
                "Actual values must contain only finite numbers."
            )

        if not np.all(np.isfinite(predicted)):
            raise ValueError(
                "Predicted values must contain only finite numbers."
            )