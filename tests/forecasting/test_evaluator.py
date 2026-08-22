import pandas as pd
import pytest

from src.forecasting.evaluator import ForecastEvaluator


def test_mae():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.mae(actual, predicted)

    assert result == pytest.approx(7 / 3)


def test_rmse():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.rmse(actual, predicted)

    expected = ((4 + 4 + 9) / 3) ** 0.5

    assert result == pytest.approx(expected)


def test_mape():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.mape(actual, predicted)

    expected = (
        abs(10 - 12) / 10
        + abs(20 - 18) / 20
        + abs(30 - 33) / 30
    ) / 3 * 100

    assert result == pytest.approx(expected)


def test_wape():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.wape(actual, predicted)

    expected = (
        abs(10 - 12)
        + abs(20 - 18)
        + abs(30 - 33)
    ) / (10 + 20 + 30) * 100

    assert result == pytest.approx(expected)


def test_evaluate_returns_all_metrics():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.evaluate(actual, predicted)

    assert "mae" in result
    assert "rmse" in result
    assert "mape" in result
    assert "wape" in result


def test_evaluate_preserves_metric_values():
    evaluator = ForecastEvaluator()

    actual = pd.Series([10, 20, 30])
    predicted = pd.Series([12, 18, 33])

    result = evaluator.evaluate(actual, predicted)

    assert result["mae"] == pytest.approx(7 / 3)