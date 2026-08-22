from __future__ import annotations

import numpy as np


def mae(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """Mean Absolute Error."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.mean(
            np.abs(actual - predicted)
        )
    )


def rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """Root Mean Squared Error."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.sqrt(
            np.mean(
                (actual - predicted) ** 2
            )
        )
    )


def mape(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """
    Mean Absolute Percentage Error.

    Zero actual values are excluded from the denominator
    to avoid division by zero.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mask = actual != 0

    if not np.any(mask):
        return 0.0

    return float(
        np.mean(
            np.abs(
                (actual[mask] - predicted[mask])
                / actual[mask]
            )
        )
        * 100
    )


def forecasting_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate the complete forecasting metric set."""

    return {
        "mae": mae(
            actual,
            predicted,
        ),
        "rmse": rmse(
            actual,
            predicted,
        ),
        "mape": mape(
            actual,
            predicted,
        ),
    }