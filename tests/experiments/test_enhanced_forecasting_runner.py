from __future__ import annotations

import json

import pandas as pd
import pytest

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.runners import (
    run_enhanced_forecasting as runner,
)


@pytest.fixture
def fake_forecaster(monkeypatch):

    class FakeForecaster:

        def __init__(
            self,
            n_estimators,
            random_state,
        ):

            pass

        def fit(self, demand):

            pass

        def predict_next(self, history):

            return history[-1]

    monkeypatch.setattr(
        runner.comparison,
        "MLForecaster",
        FakeForecaster,
    )


def make_dataset():

    return pd.DataFrame(
        {
            "sku": ["SKU-001"] * 100,
            "date": pd.date_range(
                "2024-01-01",
                periods=100,
            ),
            "demand": [
                day % 7
                for day in range(100)
            ],
        }
    )


def test_runner_retains_all_forecast_records(
    fake_forecaster,
):

    data = make_dataset()

    metrics, predictions, validation = (
        runner.run_enhanced_forecasting(
            data,
            ExperimentConfig(),
            "synthetic",
        )
    )

    assert len(metrics) == 4

    assert len(predictions) == 60

    assert len(validation) == 3

    assert set(
        metrics["test_observations"]
    ) == {15}

    assert not predictions.duplicated(
        ["sku", "model", "target_date"]
    ).any()

    origin = pd.to_datetime(
        predictions["forecast_origin"]
    )

    target = pd.to_datetime(
        predictions["target_date"]
    )

    assert (
        target - origin
        == pd.Timedelta(days=1)
    ).all()

    selected = validation[
        validation["selected"]
    ]

    assert len(selected) == 1

    assert selected.iloc[0]["n_estimators"] == 100

    for model, group in predictions.groupby("model"):

        expected_mae = (
            group["actual"]
            - group["predicted"]
        ).abs().mean()

        recorded_mae = metrics.loc[
            metrics["model"] == model,
            "mae",
        ].iloc[0]

        assert recorded_mae == pytest.approx(
            expected_mae
        )


def test_first_prediction_cannot_see_first_test_actual(
    fake_forecaster,
):

    original = make_dataset()

    modified = original.copy()

    modified.loc[85, "demand"] = 999

    _, first, first_validation = (
        runner.run_enhanced_forecasting(
            original,
            ExperimentConfig(),
            "synthetic",
        )
    )

    _, second, second_validation = (
        runner.run_enhanced_forecasting(
            modified,
            ExperimentConfig(),
            "synthetic",
        )
    )

    first_target = first["target_date"].min()

    first_forecasts = first[
        first["target_date"] == first_target
    ].sort_values("model")

    second_forecasts = second[
        second["target_date"] == first_target
    ].sort_values("model")

    assert (
        first_forecasts["predicted"].tolist()
        == second_forecasts["predicted"].tolist()
    )

    pd.testing.assert_frame_equal(
        first_validation,
        second_validation,
    )


@pytest.mark.parametrize(
    "case",
    ["missing", "incorrect"],
)
def test_runner_rejects_invalid_m5_partitions(
    fake_forecaster,
    case,
):

    data = make_dataset()

    if case == "incorrect":

        data["partition"] = (
            ["TRAIN"] * 70
            + ["VALIDATION"] * 15
            + ["TEST"] * 15
        )

        data.loc[85, "partition"] = "TRAIN"

    with pytest.raises(ValueError):

        runner.run_enhanced_forecasting(
            data,
            ExperimentConfig(),
            "m5",
        )


def test_runner_rejects_non_consecutive_dates(
    fake_forecaster,
):

    data = make_dataset().drop(index=10)

    with pytest.raises(
        ValueError,
        match="Non-consecutive",
    ):

        runner.run_enhanced_forecasting(
            data,
            ExperimentConfig(),
            "synthetic",
        )


def test_summary_reports_undefined_metric_coverage(
    fake_forecaster,
):

    data = make_dataset()

    data.loc[7, "demand"] = 1
    data.loc[85:, "demand"] = 0

    metrics, _, _ = (
        runner.run_enhanced_forecasting(
            data,
            ExperimentConfig(),
            "synthetic",
        )
    )

    summary = runner.summarise_forecasting(
        metrics
    )

    assert (
        summary["mean_wape_pct"].isna()
    ).all()

    assert (
        summary["mean_mape_positive_pct"].isna()
    ).all()

    assert (
        summary["mase_defined_series"] == 1
    ).all()

    assert (
        summary["wape_defined_series"] == 0
    ).all()

    assert (
        summary["mape_defined_series"] == 0
    ).all()

    assert (
        summary["zero_actual_observations"] == 15
    ).all()


def test_m5_dataset_integrity_verification(
    tmp_path,
):

    dataset = tmp_path / "retail_sales_sample.csv"

    sampling = (
        tmp_path / "m5_sampling_manifest.json"
    )

    preparation = (
        tmp_path / "m5_preparation_manifest.json"
    )

    dataset.write_text(
        "sku,demand\nSKU-001,1\n",
        encoding="utf-8",
    )

    sampling.write_text(
        "{}",
        encoding="utf-8",
    )

    preparation.write_text(
        json.dumps(
            {
                "prepared_dataset_sha256": (
                    calculate_sha256(dataset)
                ),
                "sampling_manifest_sha256": (
                    calculate_sha256(sampling)
                ),
            }
        ),
        encoding="utf-8",
    )

    runner.verify_m5_dataset(dataset)

    dataset.write_text(
        "sku,demand\nSKU-001,99\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="dataset integrity check failed",
    ):

        runner.verify_m5_dataset(dataset)