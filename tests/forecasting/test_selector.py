from __future__ import annotations

import pandas as pd
import pytest

from src.forecasting.selector import ModelSelector # type: ignore


def comparison_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_name": [
                "naive",
                "seasonal_naive",
                "moving_average",
            ],
            "mae": [
                5.0,
                2.0,
                3.0,
            ],
            "rmse": [
                6.0,
                2.5,
                4.0,
            ],
            "mape": [
                20.0,
                10.0,
                15.0,
            ],
            "wape": [
                18.0,
                8.0,
                12.0,
            ],
        }
    )


def test_selector_returns_best_model():
    selector = ModelSelector()

    result = selector.select(
        comparison_data(),
        metric="mae",
    )

    assert result == "seasonal_naive"


def test_selector_can_use_rmse():
    selector = ModelSelector()

    result = selector.select(
        comparison_data(),
        metric="rmse",
    )

    assert result == "seasonal_naive"


def test_selector_can_use_mape():
    selector = ModelSelector()

    result = selector.select(
        comparison_data(),
        metric="mape",
    )

    assert result == "seasonal_naive"


def test_selector_can_use_wape():
    selector = ModelSelector()

    result = selector.select(
        comparison_data(),
        metric="wape",
    )

    assert result == "seasonal_naive"


def test_selector_rejects_unknown_metric():
    selector = ModelSelector()

    with pytest.raises(
        ValueError,
        match="Unknown selection metric",
    ):
        selector.select(
            comparison_data(),
            metric="accuracy",
        )


def test_selector_rejects_empty_comparison():
    selector = ModelSelector()

    with pytest.raises(
        ValueError,
        match="Comparison results cannot be empty",
    ):
        selector.select(
            pd.DataFrame(),
            metric="mae",
        )


def test_selector_rejects_missing_metric():
    selector = ModelSelector()

    data = comparison_data().drop(
        columns=["mae"]
    )

    with pytest.raises(
        KeyError,
        match="Metric not found",
    ):
        selector.select(
            data,
            metric="mae",
        )


def test_selector_rejects_missing_model_name():
    selector = ModelSelector()

    data = comparison_data().drop(
        columns=["model_name"]
    )

    with pytest.raises(
        KeyError,
        match="model_name",
    ):
        selector.select(
            data,
            metric="mae",
        )