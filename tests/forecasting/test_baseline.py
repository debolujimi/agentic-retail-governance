import pandas as pd  # type: ignore
import pytest

from src.forecasting.baseline import BaselineForecaster


def test_naive_forecast():
    forecaster = BaselineForecaster()

    result = forecaster.naive(
        [10, 20, 30],
        horizon=3,
    )

    assert result == [30.0, 30.0, 30.0]


def test_seasonal_naive_forecast():
    forecaster = BaselineForecaster()

    sales = [1, 2, 3, 4, 5, 6, 7]

    result = forecaster.seasonal_naive(
        sales,
        horizon=3,
        season_length=7,
    )

    assert result == [1.0, 2.0, 3.0]


def test_moving_average():
    forecaster = BaselineForecaster()

    result = forecaster.moving_average(
        [10, 20, 30],
        horizon=2,
        window=3,
    )

    assert result == [20.0, 20.0]


def test_empty_sales_rejected():
    forecaster = BaselineForecaster()

    with pytest.raises(ValueError):
        forecaster.naive([])


def test_invalid_horizon_rejected():
    forecaster = BaselineForecaster()

    with pytest.raises(ValueError):
        forecaster.naive([10, 20], horizon=0)


def test_forecast_series_sorts_by_date():
    forecaster = BaselineForecaster()

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-01-03",
                    "2026-01-01",
                    "2026-01-02",
                ]
            ),
            "sales": [30, 10, 20],
        }
    )

    result = forecaster.forecast_series(
        df,
        horizon=1,
        method="naive",
    )

    assert result == [30.0]