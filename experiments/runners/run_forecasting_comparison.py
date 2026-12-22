from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.baselines.forecasting import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.metrics.evaluation import (
    evaluate_forecast,
)

from experiments.models.ml_forecaster import (
    MLForecaster,
)


RANDOM_FOREST_CANDIDATES = (100, 200, 300)

BASELINE_MODELS = (
    "NAIVE",
    "MOVING_AVERAGE",
    "SEASONAL_NAIVE",
)


def split_demand(
    demand: list[float],
    config: ExperimentConfig,
) -> tuple[list[float], list[float], list[float]]:

    config.validate()

    if len(demand) < 10:
        raise ValueError("Insufficient demand history.")

    if min(
        config.train_ratio,
        config.validation_ratio,
        config.test_ratio,
    ) <= 0:
        raise ValueError(
            "All dataset split ratios must be positive."
        )

    train_end = int(
        len(demand) * config.train_ratio
    )

    validation_end = train_end + int(
        len(demand) * config.validation_ratio
    )

    train = demand[:train_end]
    validation = demand[train_end:validation_end]
    test = demand[validation_end:]

    if len(train) < 4 or not validation or not test:
        raise ValueError(
            "Insufficient observations in dataset partitions."
        )

    return train, validation, test


def iter_sku_demand(dataframe: pd.DataFrame):

    required = {"sku", "date", "demand"}

    if not required.issubset(dataframe.columns):
        raise ValueError(
            "Dataset must contain sku, date and demand."
        )

    data = dataframe.copy()

    if data["sku"].isna().any():
        raise ValueError("SKU identifiers cannot be missing.")

    data["date"] = pd.to_datetime(
        data["date"],
        errors="raise",
    )

    if data["date"].isna().any():
        raise ValueError("Dates cannot be missing.")

    data["demand"] = pd.to_numeric(
        data["demand"],
        errors="raise",
    )

    demand_values = data["demand"].to_numpy(dtype=float)

    if (
        not np.isfinite(demand_values).all()
        or (demand_values < 0).any()
    ):
        raise ValueError(
            "Demand must be finite and non-negative."
        )

    if data.duplicated(["sku", "date"]).any():
        raise ValueError(
            "Duplicate SKU-date observations detected."
        )

    for sku, group in data.groupby("sku", sort=False):

        ordered = group.sort_values("date")

        yield sku, ordered["demand"].astype(float).tolist()


def rolling_one_step_forecasts(
    initial_history: list[float],
    actual: list[float],
    predict_next: Callable[[list[float]], float],
) -> list[float]:
    """
    Predict each target before revealing its actual value.

    All models use the same expanding observation history.
    """

    if not initial_history or not actual:
        raise ValueError(
            "History and evaluation observations are required."
        )

    history = list(initial_history)
    predictions = []

    for actual_value in actual:

        prediction = float(
            predict_next(history)
        )

        if not np.isfinite(prediction):
            raise ValueError("Non-finite forecast generated.")

        predictions.append(prediction)

        history.append(float(actual_value))

    return predictions


def metric_dictionary(
    actual: list[float],
    predictions: list[float],
) -> dict:

    metrics = evaluate_forecast(
        actual,
        predictions,
    )

    return {
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mape": metrics.mape,
    }


def evaluate_random_forest_on_validation(
    train: list[float],
    validation: list[float],
    n_estimators: int,
    random_state: int = 42,
) -> dict:

    model = MLForecaster(
        n_estimators=n_estimators,
        random_state=random_state,
    )

    model.fit(pd.Series(train, dtype=float))

    predictions = rolling_one_step_forecasts(
        initial_history=train,
        actual=validation,
        predict_next=model.predict_next,
    )

    return {
        "n_estimators": n_estimators,
        **metric_dictionary(validation, predictions),
    }


def select_random_forest_complexity(
    train: list[float],
    validation: list[float],
    random_state: int = 42,
) -> tuple[int, pd.DataFrame]:

    results = []

    for n_estimators in RANDOM_FOREST_CANDIDATES:

        results.append(
            evaluate_random_forest_on_validation(
                train=train,
                validation=validation,
                n_estimators=n_estimators,
                random_state=random_state,
            )
        )

    validation_results = pd.DataFrame(results)

    selected = validation_results.sort_values(
        ["mae", "rmse", "n_estimators"]
    ).iloc[0]

    return (
        int(selected["n_estimators"]),
        validation_results,
    )


def evaluate_baseline_model(
    model_name: str,
    train: list[float],
    validation: list[float],
    test: list[float],
    horizon: int,
) -> dict:

    predictors = {

        "NAIVE": lambda history: naive_forecast(
            history,
            1,
        )[0],

        "MOVING_AVERAGE": lambda history:
            moving_average_forecast(
                history,
                1,
                window=7,
            )[0],

        "SEASONAL_NAIVE": lambda history:
            seasonal_naive_forecast(
                history,
                1,
                season_length=7,
            )[0],
    }

    if model_name not in predictors:
        raise ValueError(
            f"Unknown baseline model: {model_name}"
        )

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    actual = test[:horizon]

    predictions = rolling_one_step_forecasts(
        initial_history=train + validation,
        actual=actual,
        predict_next=predictors[model_name],
    )

    return metric_dictionary(actual, predictions)


def evaluate_final_random_forest(
    train: list[float],
    validation: list[float],
    test: list[float],
    horizon: int,
    n_estimators: int,
    random_state: int = 42,
) -> dict:

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    final_training_data = train + validation

    model = MLForecaster(
        n_estimators=n_estimators,
        random_state=random_state,
    )

    model.fit(
        pd.Series(final_training_data, dtype=float)
    )

    actual = test[:horizon]

    predictions = rolling_one_step_forecasts(
        initial_history=final_training_data,
        actual=actual,
        predict_next=model.predict_next,
    )

    return metric_dictionary(actual, predictions)


def run_forecasting_comparison(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:

    config.validate()

    results = []

    for sku, demand in iter_sku_demand(dataframe):

        train, validation, test = split_demand(
            demand,
            config,
        )

        # Evaluate the complete held-out test period.
        horizon = len(test)

        common = {
            "sku": sku,
            "train_observations": len(train),
            "validation_observations": len(validation),
            "test_observations": horizon,
        }

        for model_name in BASELINE_MODELS:

            metrics = evaluate_baseline_model(
                model_name=model_name,
                train=train,
                validation=validation,
                test=test,
                horizon=horizon,
            )

            results.append(
                {
                    **common,
                    "model": model_name,
                    "n_estimators": None,
                    **metrics,
                }
            )

        selected, validation_results = (
            select_random_forest_complexity(
                train=train,
                validation=validation,
                random_state=config.random_seed,
            )
        )

        metrics = evaluate_final_random_forest(
            train=train,
            validation=validation,
            test=test,
            horizon=horizon,
            n_estimators=selected,
            random_state=config.random_seed,
        )

        results.append(
            {
                **common,
                "model": "RANDOM_FOREST",
                "n_estimators": selected,
                **metrics,
            }
        )

        print(
            f"{sku}: selected Random Forest = "
            f"{selected} trees"
        )

        print(
            validation_results.to_string(index=False)
        )

    columns = [
        "sku",
        "model",
        "n_estimators",
        "train_observations",
        "validation_observations",
        "test_observations",
        "mae",
        "rmse",
        "mape",
    ]

    return pd.DataFrame(
        results,
        columns=columns,
    )


def main() -> None:

    config = ExperimentConfig()

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    output_path = Path(
        "experiments/results/enhanced/"
        "forecasting_comparison.csv"
    )

    dataframe = pd.read_csv(dataset_path)

    results = run_forecasting_comparison(
        dataframe=dataframe,
        config=config,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(output_path, index=False)

    summary = (
        results.groupby("model")[
            ["mae", "rmse", "mape"]
        ]
        .mean()
        .sort_values("mae")
    )

    print("\nCorrected forecasting comparison complete.")

    print("\nMean per-SKU test performance:")
    print(summary)

    print(
        "\nTotal out-of-sample forecasts:",
        results["test_observations"].sum(),
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()