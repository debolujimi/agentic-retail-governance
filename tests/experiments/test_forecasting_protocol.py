from __future__ import annotations

import pandas as pd
import pytest

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.runners import (
    run_forecasting_comparison as comparison,
)


def test_rolling_forecast_reveals_actual_after_prediction():

    initial = [1.0, 2.0, 3.0]
    observed_histories = []

    def predictor(history):

        observed_histories.append(tuple(history))

        return history[-1]

    predictions = comparison.rolling_one_step_forecasts(
        initial_history=initial,
        actual=[4.0, 5.0, 6.0],
        predict_next=predictor,
    )

    assert predictions == [3.0, 4.0, 5.0]

    assert observed_histories == [
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0, 4.0),
        (1.0, 2.0, 3.0, 4.0, 5.0),
    ]

    assert initial == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "model_name, expected_mae",
    [
        ("NAIVE", 1.0),
        ("MOVING_AVERAGE", 4.0),
        ("SEASONAL_NAIVE", 7.0),
    ],
)
def test_baselines_use_rolling_evaluation(
    model_name,
    expected_mae,
):

    metrics = comparison.evaluate_baseline_model(
        model_name=model_name,
        train=list(range(1, 8)),
        validation=[8.0, 9.0],
        test=list(range(10, 20)),
        horizon=10,
    )

    assert metrics["mae"] == pytest.approx(
        expected_mae
    )


@pytest.mark.parametrize(
    "period",
    ["validation", "test"],
)
def test_random_forest_respects_forecast_alignment(
    monkeypatch,
    period,
):

    fitted = []
    histories = []

    class FakeForecaster:

        def __init__(self, **kwargs):
            pass

        def fit(self, demand):
            fitted.append(demand.tolist())

        def predict_next(self, history):
            histories.append(tuple(history))
            return history[-1]

    monkeypatch.setattr(
        comparison,
        "MLForecaster",
        FakeForecaster,
    )

    train = [1.0, 2.0, 3.0, 4.0]
    validation = [5.0, 6.0]
    test = [7.0, 8.0, 9.0]

    if period == "validation":

        metrics = (
            comparison.evaluate_random_forest_on_validation(
                train,
                validation,
                n_estimators=100,
            )
        )

        assert fitted == [train]

        assert histories[0] == tuple(train)

        assert histories[1] == tuple(
            train + [5.0]
        )

    else:

        metrics = comparison.evaluate_final_random_forest(
            train,
            validation,
            test,
            horizon=3,
            n_estimators=100,
        )

        assert fitted == [train + validation]

        assert histories[0] == tuple(
            train + validation
        )

        assert histories[-1] == tuple(
            train + validation + [7.0, 8.0]
        )

    assert metrics["mae"] == pytest.approx(1.0)


def test_comparison_evaluates_complete_test_partition(
    monkeypatch,
):

    seeds = []

    class FakeForecaster:

        def __init__(
            self,
            n_estimators,
            random_state,
        ):
            seeds.append(random_state)

        def fit(self, demand):
            pass

        def predict_next(self, history):
            return history[-1]

    monkeypatch.setattr(
        comparison,
        "MLForecaster",
        FakeForecaster,
    )

    data = pd.DataFrame(
        {
            "sku": ["SKU-001"] * 365,
            "date": pd.date_range(
                "2024-01-01",
                periods=365,
            ),
            "demand": range(1, 366),
        }
    )

    config = ExperimentConfig(
        random_seed=123,
        forecast_horizon=7,
    )

    results = comparison.run_forecasting_comparison(
        dataframe=data,
        config=config,
    )

    assert len(results) == 4

    assert set(results["train_observations"]) == {255}
    assert set(results["validation_observations"]) == {54}
    assert set(results["test_observations"]) == {56}

    assert results["test_observations"].sum() == 224

    assert set(results["model"]) == {
        "NAIVE",
        "MOVING_AVERAGE",
        "SEASONAL_NAIVE",
        "RANDOM_FOREST",
    }

    assert seeds == [123, 123, 123, 123]