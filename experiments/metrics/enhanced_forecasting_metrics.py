from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnhancedForecastMetrics:

    mae: float
    rmse: float
    mase: float
    wape_pct: float
    mape_positive_pct: float

    mase_scale: float

    test_observations: int
    zero_actual_observations: int
    mape_observations: int

    actual_total: float
    absolute_error_sum: float
    squared_error_sum: float


def _validate_series(
    values,
    name: str,
) -> np.ndarray:

    array = np.asarray(
        values,
        dtype=float,
    )

    if array.ndim != 1:

        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if array.size == 0:

        raise ValueError(
            f"{name} cannot be empty."
        )

    if not np.isfinite(array).all():

        raise ValueError(
            f"{name} must contain finite values."
        )

    if (array < 0).any():

        raise ValueError(
            f"{name} cannot contain negative values."
        )

    return array


def seasonal_mase_scale(
    history,
    season_length: int = 7,
) -> float:
    """
    Calculate the historical seasonal-naive MAE
    used to scale out-of-sample forecast errors.
    """

    if (
        not isinstance(season_length, int)
        or season_length <= 0
    ):

        raise ValueError(
            "Season length must be a positive integer."
        )

    historical = _validate_series(
        history,
        "History",
    )

    if len(historical) <= season_length:

        raise ValueError(
            "History must exceed the seasonal lag."
        )

    differences = np.abs(
        historical[season_length:]
        - historical[:-season_length]
    )

    return float(
        differences.mean()
    )


def evaluate_enhanced_forecast(
    actual,
    predicted,
    history,
    season_length: int = 7,
) -> EnhancedForecastMetrics:
    """
    Evaluate non-negative retail sales forecasts.

    Historical scaling uses only pre-test observations.
    Undefined ratio metrics are represented by NaN.
    """

    actual = _validate_series(
        actual,
        "Actual observations",
    )

    predicted = _validate_series(
        predicted,
        "Predicted observations",
    )

    if len(actual) != len(predicted):

        raise ValueError(
            "Actual and predicted observations "
            "must have equal lengths."
        )

    errors = actual - predicted

    absolute_errors = np.abs(errors)
    squared_errors = np.square(errors)

    absolute_error_sum = float(
        absolute_errors.sum()
    )

    squared_error_sum = float(
        squared_errors.sum()
    )

    actual_total = float(
        actual.sum()
    )

    mae = float(
        absolute_errors.mean()
    )

    rmse = float(
        np.sqrt(squared_errors.mean())
    )

    scale = seasonal_mase_scale(
        history,
        season_length=season_length,
    )

    if scale > 0:

        mase = mae / scale

    else:

        mase = float("nan")

    if actual_total > 0:

        wape_pct = (
            absolute_error_sum
            / actual_total
            * 100
        )

    else:

        wape_pct = float("nan")

    positive_mask = actual > 0

    mape_observations = int(
        positive_mask.sum()
    )

    if mape_observations > 0:

        mape_positive_pct = float(
            np.mean(
                absolute_errors[positive_mask]
                / actual[positive_mask]
            ) * 100
        )

    else:

        mape_positive_pct = float("nan")

    return EnhancedForecastMetrics(
        mae=mae,
        rmse=rmse,
        mase=mase,
        wape_pct=wape_pct,
        mape_positive_pct=mape_positive_pct,
        mase_scale=scale,
        test_observations=len(actual),
        zero_actual_observations=int(
            (actual == 0).sum()
        ),
        mape_observations=mape_observations,
        actual_total=actual_total,
        absolute_error_sum=absolute_error_sum,
        squared_error_sum=squared_error_sum,
    )