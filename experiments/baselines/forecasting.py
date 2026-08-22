from __future__ import annotations

import numpy as np


def naive_forecast(
    history: list[float],
    horizon: int,
) -> list[float]:
    """
    Forecast using the most recent observation.
    """

    if not history:
        raise ValueError(
            "history cannot be empty."
        )

    return [
        float(history[-1])
        for _ in range(horizon)
    ]


def moving_average_forecast(
    history: list[float],
    horizon: int,
    window: int = 7,
) -> list[float]:
    """
    Forecast using the mean of the most recent
    observations.
    """

    if not history:
        raise ValueError(
            "history cannot be empty."
        )

    if window <= 0:
        raise ValueError(
            "window must be positive."
        )

    values = history[-window:]

    forecast = float(
        np.mean(values)
    )

    return [
        forecast
        for _ in range(horizon)
    ]


def seasonal_naive_forecast(
    history: list[float],
    horizon: int,
    season_length: int = 7,
) -> list[float]:
    """
    Seasonal-naive forecast using the previous
    seasonal cycle.
    """

    if len(history) < season_length:
        return naive_forecast(
            history,
            horizon,
        )

    seasonal_values = history[
        -season_length:
    ]

    return [
        float(
            seasonal_values[
                i % season_length
            ]
        )
        for i in range(horizon)
    ]