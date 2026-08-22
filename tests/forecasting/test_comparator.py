from __future__ import annotations

import pandas as pd
import pytest

from src.forecasting.baseline import BaselineForecaster
from src.forecasting.comparator import (
    ForecastModelComparator,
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


def test_comparator_returns_dataframe():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
            "moving_average",
        ],
    )

    assert isinstance(result, pd.DataFrame)


def test_comparator_evaluates_all_methods():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
            "moving_average",
        ],
    )

    assert len(result) == 3

    assert result["model_name"].tolist() == [
        "naive",
        "seasonal_naive",
        "moving_average",
    ]


def test_comparator_contains_metrics():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
        ],
    )

    assert set(
        [
            "model_name",
            "mae",
            "rmse",
            "mape",
            "wape",
        ]
    ).issubset(result.columns)


def test_comparator_returns_numeric_metrics():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
        ],
    )

    for column in [
        "mae",
        "rmse",
        "mape",
        "wape",
    ]:
        assert pd.api.types.is_numeric_dtype(
            result[column]
        )


def test_comparator_can_select_best_model():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
            "moving_average",
        ],
    )

    best = comparator.select_best(
        result,
        metric="mae",
    )

    assert isinstance(best, str)

    assert best in [
        "naive",
        "seasonal_naive",
        "moving_average",
    ]


def test_comparator_rejects_unknown_metric():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    result = comparator.compare(
        sample_data(),
        horizon=3,
        methods=[
            "naive",
            "seasonal_naive",
        ],
    )

    with pytest.raises(
        ValueError,
        match="Unknown evaluation metric",
    ):
        comparator.select_best(
            result,
            metric="accuracy",
        )


def test_comparator_rejects_empty_methods():
    comparator = ForecastModelComparator(
        model=BaselineForecaster(),
    )

    with pytest.raises(
        ValueError,
        match="At least one forecasting method",
    ):
        comparator.compare(
            sample_data(),
            horizon=3,
            methods=[],
        )