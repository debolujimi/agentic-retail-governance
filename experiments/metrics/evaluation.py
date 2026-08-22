from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForecastMetrics:
    mae: float
    rmse: float
    mape: float


def mean_absolute_error(
    actual: list[float],
    predicted: list[float],
) -> float:

    if len(actual) != len(predicted):
        raise ValueError(
            "actual and predicted must have equal length."
        )

    actual_array = np.asarray(
        actual,
        dtype=float,
    )

    predicted_array = np.asarray(
        predicted,
        dtype=float,
    )

    return float(
        np.mean(
            np.abs(
                actual_array
                - predicted_array
            )
        )
    )


def root_mean_squared_error(
    actual: list[float],
    predicted: list[float],
) -> float:

    if len(actual) != len(predicted):
        raise ValueError(
            "actual and predicted must have equal length."
        )

    actual_array = np.asarray(
        actual,
        dtype=float,
    )

    predicted_array = np.asarray(
        predicted,
        dtype=float,
    )

    return float(
        np.sqrt(
            np.mean(
                (
                    actual_array
                    - predicted_array
                )
                ** 2
            )
        )
    )


def mean_absolute_percentage_error(
    actual: list[float],
    predicted: list[float],
) -> float:

    if len(actual) != len(predicted):
        raise ValueError(
            "actual and predicted must have equal length."
        )

    actual_array = np.asarray(
        actual,
        dtype=float,
    )

    predicted_array = np.asarray(
        predicted,
        dtype=float,
    )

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


def evaluate_forecast(
    actual: list[float],
    predicted: list[float],
) -> ForecastMetrics:

    return ForecastMetrics(
        mae=mean_absolute_error(
            actual,
            predicted,
        ),
        rmse=root_mean_squared_error(
            actual,
            predicted,
        ),
        mape=mean_absolute_percentage_error(
            actual,
            predicted,
        ),
    )