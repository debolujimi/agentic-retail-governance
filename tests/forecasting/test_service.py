from __future__ import annotations

import pandas as pd
import pytest

from src.forecasting.baseline import BaselineForecaster
from src.forecasting.service import ForecastingService # type: ignore


def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2026-01-01",
                periods=14,
                freq="D",
            ),
            "sales": [
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                34,
                36,
            ],
        }
    )


def test_service_returns_structured_forecast_result():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
    )

    assert result.selected_model in [
        "naive",
        "seasonal_naive",
        "moving_average",
    ]

    assert len(result.predictions) == 3


def test_service_returns_model_comparison():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
    )

    assert isinstance(
        result.comparison,
        pd.DataFrame,
    )

    assert len(result.comparison) >= 1


def test_service_selects_best_model():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
    )

    assert result.selected_model in (
        result.comparison["model_name"].tolist()
    )


def test_service_returns_metrics():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
    )

    assert isinstance(
        result.metrics,
        dict,
    )

    assert set(
        [
            "mae",
            "rmse",
            "mape",
            "wape",
        ]
    ).issubset(
        result.metrics.keys()
    )


def test_service_preserves_forecast_dates():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
    )

    expected_dates = pd.date_range(
        "2026-01-12",
        periods=3,
        freq="D",
    )

    assert result.predictions.index.equals(
        expected_dates
    )


def test_service_accepts_custom_methods():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "moving_average",
        ],
    )

    assert set(
        result.comparison["model_name"]
    ) == {
        "naive",
        "moving_average",
    }


def test_service_supports_custom_selection_metric():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    result = service.forecast(
        sample_data(),
        horizon=3,
        metric="rmse",
    )

    assert result.selected_model in (
        result.comparison["model_name"].tolist()
    )


def test_service_rejects_invalid_metric():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    with pytest.raises(
        ValueError,
        match="Unknown evaluation metric",
    ):
        service.forecast(
            sample_data(),
            horizon=3,
            metric="accuracy",
        )


def test_service_rejects_empty_methods():
    service = ForecastingService(
        model=BaselineForecaster(),
    )

    with pytest.raises(
        ValueError,
        match="At least one forecasting method",
    ):
        service.forecast(
            sample_data(),
            horizon=3,
            methods=[],
        )