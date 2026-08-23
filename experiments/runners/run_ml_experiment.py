from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.metrics.evaluation import (
    evaluate_forecast,
)

from experiments.models.ml_forecaster import (
    MLForecaster,
)


MODEL_CANDIDATES = (
    100,
    200,
    300,
)


def _rolling_forecast(
    model: MLForecaster,
    training_history: list[float],
    actual: list[float],
) -> list[float]:
    """
    Perform fixed-model rolling one-step-ahead forecasting.

    The model is fitted before forecasting begins. After each
    prediction, the observed actual value is appended to the
    history so that the next prediction has access to the
    newly observed demand.
    """

    history = list(training_history)

    predictions: list[float] = []

    for actual_value in actual:

        history_series = pd.Series(
            history,
            dtype=float,
        )

        prediction = model.predict(
            history_series
        )[-1]

        predictions.append(
            float(prediction)
        )

        history.append(
            float(actual_value)
        )

    return predictions


def _split_demand(
    demand: list[float],
    config: ExperimentConfig,
) -> tuple[
    list[float],
    list[float],
    list[float],
]:

    if len(demand) < 10:
        raise ValueError(
            "Demand history is too short for "
            "train/validation/test evaluation."
        )

    n = len(demand)

    train_end = int(
        n * config.train_ratio
    )

    validation_end = (
        train_end
        + int(n * config.validation_ratio)
    )

    train = demand[
        :train_end
    ]

    validation = demand[
        train_end:validation_end
    ]

    test = demand[
        validation_end:
    ]

    if not train:
        raise ValueError(
            "Training set cannot be empty."
        )

    if not validation:
        raise ValueError(
            "Validation set cannot be empty."
        )

    if not test:
        raise ValueError(
            "Test set cannot be empty."
        )

    return (
        train,
        validation,
        test,
    )


def _select_model(
    train: list[float],
    validation: list[float],
    random_state: int,
) -> int:
    """
    Select the Random Forest complexity using the validation set.

    The test set is not accessed during model selection.
    """

    validation_results: list[
        tuple[int, float]
    ] = []

    for n_estimators in MODEL_CANDIDATES:

        model = MLForecaster(
            n_estimators=n_estimators,
            random_state=random_state,
        )

        model.fit(
            pd.Series(
                train,
                dtype=float,
            )
        )

        predictions = _rolling_forecast(
            model=model,
            training_history=train,
            actual=validation,
        )

        metrics = evaluate_forecast(
            validation,
            predictions,
        )

        validation_results.append(
            (
                n_estimators,
                metrics.mae,
            )
        )

    return min(
        validation_results,
        key=lambda item: item[1],
    )[0]


def run_ml_experiment(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:

    config.validate()

    results: list[dict] = []

    for sku in dataframe["sku"].unique():

        sku_data = (
            dataframe[
                dataframe["sku"] == sku
            ]
            .sort_values("date")
        )

        demand = (
            sku_data["demand"]
            .astype(float)
            .tolist()
        )

        (
            train,
            validation,
            test,
        ) = _split_demand(
            demand,
            config,
        )

        selected_estimators = _select_model(
            train=train,
            validation=validation,
            random_state=config.random_seed,
        )

        # Refit the selected model on all information available
        # before the final test period.
        training_data = (
            train + validation
        )

        model = MLForecaster(
            n_estimators=selected_estimators,
            random_state=config.random_seed,
        )

        model.fit(
            pd.Series(
                training_data,
                dtype=float,
            )
        )

        horizon = min(
            config.forecast_horizon,
            len(test),
        )

        actual = test[
            :horizon
        ]

        predictions = _rolling_forecast(
            model=model,
            training_history=training_data,
            actual=actual,
        )

        metrics = evaluate_forecast(
            actual,
            predictions,
        )

        results.append(
            {
                "sku": sku,
                "model": "RANDOM_FOREST",
                "n_estimators": (
                    selected_estimators
                ),
                "train_observations": len(train),
                "validation_observations": (
                    len(validation)
                ),
                "test_observations": len(actual),
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "mape": metrics.mape,
            }
        )

    return pd.DataFrame(
        results
    )


def main() -> None:

    config = ExperimentConfig()
    config.validate()

    dataset_path = Path(
        "experiments/data/retail_demand.csv"
    )

    output_path = Path(
        "experiments/results/ml_results.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    results = run_ml_experiment(
        dataframe=dataframe,
        config=config,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nMachine-learning experiment completed."
    )

    print(
        "\nOverall test performance:"
    )

    print(
        results[
            ["mae", "rmse", "mape"]
        ].mean()
    )

    print(
        "\nSelected model complexity:"
    )

    print(
        results[
            ["sku", "n_estimators"]
        ].to_string(index=False)
    )

    print(
        "\nResults by SKU:"
    )

    print(
        results.to_string(index=False)
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()