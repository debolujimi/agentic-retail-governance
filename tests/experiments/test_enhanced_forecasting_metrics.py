from __future__ import annotations

import math

import pytest

from experiments.metrics.enhanced_forecasting_metrics import (
    evaluate_enhanced_forecast,
    seasonal_mase_scale,
)


def test_metrics_match_known_calculations():

    result = evaluate_enhanced_forecast(
        actual=[0, 2, 4],
        predicted=[1, 1, 5],
        history=[0, 2, 1, 3],
        season_length=1,
    )

    assert result.mae == pytest.approx(1.0)

    assert result.rmse == pytest.approx(1.0)

    assert result.mase == pytest.approx(0.6)

    assert result.wape_pct == pytest.approx(50.0)

    assert result.mape_positive_pct == pytest.approx(
        37.5
    )

    assert result.test_observations == 3

    assert result.zero_actual_observations == 1

    assert result.mape_observations == 2

    assert result.actual_total == 6.0

    assert result.absolute_error_sum == 3.0

    assert result.squared_error_sum == 3.0


def test_zero_sales_are_included_in_absolute_errors():

    result = evaluate_enhanced_forecast(
        actual=[0, 2],
        predicted=[4, 2],
        history=[0, 1, 0, 1],
        season_length=1,
    )

    assert result.mae == pytest.approx(2.0)

    assert result.wape_pct == pytest.approx(200.0)

    assert result.mape_positive_pct == 0.0

    assert result.mape_observations == 1


def test_all_zero_sales_have_undefined_percentage_metrics():

    result = evaluate_enhanced_forecast(
        actual=[0, 0],
        predicted=[1, 2],
        history=[0, 1, 0],
        season_length=1,
    )

    assert result.mae == pytest.approx(1.5)

    assert result.mase == pytest.approx(1.5)

    assert math.isnan(result.wape_pct)

    assert math.isnan(result.mape_positive_pct)

    assert result.mape_observations == 0


def test_zero_historical_scale_produces_undefined_mase():

    result = evaluate_enhanced_forecast(
        actual=[1, 3],
        predicted=[2, 2],
        history=[2] * 10,
        season_length=7,
    )

    assert result.mase_scale == 0.0

    assert math.isnan(result.mase)

    assert result.mae == pytest.approx(1.0)


def test_weekly_seasonal_scaling():

    history = list(
        range(1, 16)
    )

    scale = seasonal_mase_scale(
        history,
        season_length=7,
    )

    assert scale == pytest.approx(7.0)

    result = evaluate_enhanced_forecast(
        actual=[16, 17],
        predicted=[15, 16],
        history=history,
        season_length=7,
    )

    assert result.mase == pytest.approx(
        1 / 7
    )


def test_mase_scale_does_not_depend_on_test_values():

    history = list(
        range(1, 16)
    )

    first = evaluate_enhanced_forecast(
        actual=[16, 17],
        predicted=[15, 16],
        history=history,
    )

    second = evaluate_enhanced_forecast(
        actual=[100, 200],
        predicted=[15, 16],
        history=history,
    )

    assert first.mase_scale == second.mase_scale


@pytest.mark.parametrize(
    "actual, predicted, history",
    [
        ([], [], [1, 2, 3]),
        ([1, 2], [1], [1, 2, 3]),
        ([float("nan")], [1], [1, 2, 3]),
        ([-1], [1], [1, 2, 3]),
        ([1], [-1], [1, 2, 3]),
        ([1], [1], [1, float("inf"), 3]),
        ([[1, 2]], [[1, 2]], [1, 2, 3]),
    ],
)
def test_invalid_series_are_rejected(
    actual,
    predicted,
    history,
):

    with pytest.raises(ValueError):

        evaluate_enhanced_forecast(
            actual=actual,
            predicted=predicted,
            history=history,
            season_length=1,
        )


@pytest.mark.parametrize(
    "season_length",
    [0, -1],
)
def test_invalid_season_length_is_rejected(
    season_length,
):

    with pytest.raises(ValueError):

        seasonal_mase_scale(
            [1, 2, 3],
            season_length=season_length,
        )


def test_insufficient_scaling_history_is_rejected():

    with pytest.raises(ValueError):

        seasonal_mase_scale(
            [1, 2, 3],
            season_length=7,
        )