from __future__ import annotations

import pandas as pd
import pytest

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.runners.run_ml_experiment import (
    _split_demand,
    run_ml_experiment,
)


def make_dataset(
    n_skus: int = 2,
    n_days: int = 100,
) -> pd.DataFrame:

    rows = []

    for sku_index in range(
        1,
        n_skus + 1,
    ):

        for day in range(
            n_days
        ):

            rows.append(
                {
                    "sku": f"SKU-{sku_index:03d}",
                    "date": (
                        f"2026-01-{day + 1:02d}"
                        if day < 28
                        else f"2026-02-{day - 27:02d}"
                    ),
                    "demand": float(
                        20
                        + sku_index
                        + (day % 7)
                    ),
                }
            )

    return pd.DataFrame(rows)


def test_split_uses_train_validation_test():

    config = ExperimentConfig()

    demand = [
        float(value)
        for value in range(100)
    ]

    train, validation, test = (
        _split_demand(
            demand,
            config,
        )
    )

    assert len(train) == 70
    assert len(validation) == 15
    assert len(test) == 15

    assert (
        len(train)
        + len(validation)
        + len(test)
        == len(demand)
    )


def test_split_rejects_short_history():

    config = ExperimentConfig()

    with pytest.raises(ValueError):

        _split_demand(
            [1.0, 2.0, 3.0],
            config,
        )


def test_ml_experiment_returns_one_result_per_sku():

    dataframe = make_dataset(
        n_skus=2,
        n_days=100,
    )

    config = ExperimentConfig(
        forecast_horizon=7,
    )

    results = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    assert len(results) == 2

    assert set(
        results["sku"]
    ) == {
        "SKU-001",
        "SKU-002",
    }


def test_ml_experiment_returns_expected_columns():

    dataframe = make_dataset(
        n_skus=2,
        n_days=100,
    )

    config = ExperimentConfig()

    results = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    expected_columns = {
        "sku",
        "model",
        "n_estimators",
        "train_observations",
        "validation_observations",
        "test_observations",
        "mae",
        "rmse",
        "mape",
    }

    assert expected_columns.issubset(
        set(results.columns)
    )


def test_ml_experiment_uses_expected_split_sizes():

    dataframe = make_dataset(
        n_skus=1,
        n_days=100,
    )

    config = ExperimentConfig()

    results = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    row = results.iloc[0]

    assert (
        row["train_observations"]
        == 70
    )

    assert (
        row["validation_observations"]
        == 15
    )

    assert (
        row["test_observations"]
        == 7
    )


def test_ml_experiment_is_deterministic():

    dataframe = make_dataset(
        n_skus=2,
        n_days=100,
    )

    config = ExperimentConfig(
        random_seed=42,
    )

    first = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    second = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )