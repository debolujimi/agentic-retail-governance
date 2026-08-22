from __future__ import annotations

import pandas as pd
import pytest

from src.forecasting.baseline import BaselineForecaster
from src.forecasting.evaluator import ForecastEvaluator
from src.forecasting.model import ForecastModel
from src.forecasting.pipeline import ForecastResult, ForecastingPipeline


class DummyForecastModel(ForecastModel):
    """
    Simple deterministic model used to test the pipeline contract.
    """

    @property
    def name(self) -> str:
        return "dummy"

    def fit(self, series: pd.Series) -> "DummyForecastModel":
        self.last_value = float(series.iloc[-1])
        return self

    def predict(self, horizon: int) -> pd.Series:
        return pd.Series(
            [self.last_value] * horizon,
            dtype=float,
        )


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


def test_pipeline_returns_forecast_result():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=3,
    )

    assert isinstance(result, ForecastResult)


def test_pipeline_splits_data_by_horizon():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=3,
    )

    assert result.train_size == 11
    assert result.test_size == 3
    assert result.horizon == 3


def test_pipeline_produces_correct_number_of_predictions():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=4,
    )

    assert len(result.predictions) == 4
    assert len(result.actual) == 4


def test_pipeline_preserves_forecast_dates():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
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


def test_pipeline_evaluates_forecast():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
        evaluator=ForecastEvaluator(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=3,
    )

    assert set(result.metrics.keys()) == {
        "mae",
        "rmse",
        "mape",
        "wape",
    }

    assert all(
        isinstance(value, float)
        for value in result.metrics.values()
    )


def test_pipeline_uses_baseline_forecaster():
    pipeline = ForecastingPipeline(
        model=BaselineForecaster(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=3,
        method="naive",
    )

    assert result.model_name == "naive"
    assert result.predictions.tolist() == [
    30.0,
    30.0,
    30.0,
]


def test_pipeline_supports_seasonal_naive():
    pipeline = ForecastingPipeline(
        model=BaselineForecaster(),
    )

    result = pipeline.run(
        sample_data(),
        horizon=3,
        method="seasonal_naive",
    )

    assert len(result.predictions) == 3

    assert result.predictions.tolist() == [
    18.0,
    20.0,
    22.0,
]


def test_pipeline_rejects_missing_sales_column():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    data = sample_data().drop(columns=["sales"])

    with pytest.raises(KeyError):
        pipeline.run(
            data,
            horizon=3,
        )


def test_pipeline_rejects_invalid_horizon():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    with pytest.raises(ValueError):
        pipeline.run(
            sample_data(),
            horizon=0,
        )


def test_pipeline_rejects_horizon_larger_than_data():
    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    with pytest.raises(ValueError):
        pipeline.run(
            sample_data(),
            horizon=14,
        )


def test_pipeline_sorts_data_chronologically():
    data = sample_data().sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
        data,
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


def test_pipeline_accepts_data_without_date_column():
    data = pd.DataFrame(
        {
            "sales": [
                10,
                20,
                30,
                40,
                50,
            ]
        }
    )

    pipeline = ForecastingPipeline(
        model=DummyForecastModel(),
    )

    result = pipeline.run(
        data,
        horizon=2,
    )

    assert len(result.predictions) == 2
    assert len(result.actual) == 2