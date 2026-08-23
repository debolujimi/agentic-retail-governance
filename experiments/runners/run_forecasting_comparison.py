from __future__ import annotations

from pathlib import Path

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


RANDOM_FOREST_CANDIDATES = (
    100,
    200,
    300,
)


def evaluate_random_forest_on_validation(
    train: list[float],
    validation: list[float],
    n_estimators: int,
) -> dict:

    model = MLForecaster(
        n_estimators=n_estimators,
        random_state=42,
    )

    model.fit(
        pd.Series(
            train,
            dtype=float,
        )
    )

    history = list(train)

    predictions: list[float] = []

    for actual_value in validation:

        prediction = model.predict(
            pd.Series(
                history,
                dtype=float,
            )
        )[-1]

        predictions.append(
            float(prediction)
        )

        # Rolling one-step-ahead validation:
        # reveal the actual observation before
        # generating the next prediction.
        history.append(
            float(actual_value)
        )

    metrics = evaluate_forecast(
        validation,
        predictions,
    )

    return {
        "n_estimators": n_estimators,
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mape": metrics.mape,
    }


def select_random_forest_complexity(
    train: list[float],
    validation: list[float],
) -> tuple[int, pd.DataFrame]:

    validation_results: list[dict] = []

    for n_estimators in RANDOM_FOREST_CANDIDATES:

        result = evaluate_random_forest_on_validation(
            train=train,
            validation=validation,
            n_estimators=n_estimators,
        )

        validation_results.append(
            result
        )

    validation_dataframe = pd.DataFrame(
        validation_results
    )

    # MAE is the primary model-selection criterion.
    selected_row = (
        validation_dataframe
        .sort_values(
            ["mae", "rmse", "n_estimators"]
        )
        .iloc[0]
    )

    selected_n_estimators = int(
        selected_row["n_estimators"]
    )

    return (
        selected_n_estimators,
        validation_dataframe,
    )


def evaluate_baseline_model(
    model_name: str,
    train: list[float],
    validation: list[float],
    test: list[float],
    horizon: int,
) -> dict:

    # Baselines do not require hyperparameter selection.
    # The validation period is therefore retained as a
    # chronological holdout and the final baseline forecast
    # is generated from train + validation.

    history = (
        train
        + validation
    )

    actual = test[:horizon]

    if model_name == "NAIVE":

        predictions = naive_forecast(
            history,
            horizon,
        )

    elif model_name == "MOVING_AVERAGE":

        predictions = moving_average_forecast(
            history,
            horizon,
            window=7,
        )

    elif model_name == "SEASONAL_NAIVE":

        predictions = seasonal_naive_forecast(
            history,
            horizon,
            season_length=7,
        )

    else:

        raise ValueError(
            f"Unknown baseline model: {model_name}"
        )

    metrics = evaluate_forecast(
        actual,
        predictions,
    )

    return {
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mape": metrics.mape,
    }


def evaluate_final_random_forest(
    train: list[float],
    validation: list[float],
    test: list[float],
    horizon: int,
    n_estimators: int,
) -> dict:

    # After validation-based model selection, combine
    # training and validation data to fit the final model.
    final_training_data = (
        train
        + validation
    )

    model = MLForecaster(
        n_estimators=n_estimators,
        random_state=42,
    )

    model.fit(
        pd.Series(
            final_training_data,
            dtype=float,
        )
    )

    history = list(
        final_training_data
    )

    actual = test[:horizon]

    predictions: list[float] = []

    for actual_value in actual:

        prediction = model.predict(
            pd.Series(
                history,
                dtype=float,
            )
        )[-1]

        predictions.append(
            float(prediction)
        )

        # Rolling one-step-ahead test evaluation.
        # The test observation becomes available only
        # after the current prediction is generated.
        history.append(
            float(actual_value)
        )

    metrics = evaluate_forecast(
        actual,
        predictions,
    )

    return {
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "mape": metrics.mape,
    }


def run_forecasting_comparison(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:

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

        if len(demand) < 10:
            raise ValueError(
                f"Insufficient observations for {sku}."
            )

        # ---------------------------------------------------------
        # CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
        # ---------------------------------------------------------

        train_end = int(
            len(demand)
            * config.train_ratio
        )

        validation_size = int(
            len(demand)
            * config.validation_ratio
        )

        validation_end = (
            train_end
            + validation_size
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

        horizon = min(
            config.forecast_horizon,
            len(test),
        )

        if horizon <= 0:
            raise ValueError(
                f"No test observations available for {sku}."
            )

        actual = test[:horizon]

        # ---------------------------------------------------------
        # BASELINE MODELS
        # ---------------------------------------------------------

        baseline_models = (
            "NAIVE",
            "MOVING_AVERAGE",
            "SEASONAL_NAIVE",
        )

        for model_name in baseline_models:

            metrics = evaluate_baseline_model(
                model_name=model_name,
                train=train,
                validation=validation,
                test=test,
                horizon=horizon,
            )

            results.append(
                {
                    "sku": sku,
                    "model": model_name,
                    "n_estimators": None,
                    "train_observations": len(train),
                    "validation_observations": len(
                        validation
                    ),
                    "test_observations": len(
                        actual
                    ),
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "mape": metrics["mape"],
                }
            )

        # ---------------------------------------------------------
        # RANDOM FOREST MODEL SELECTION
        # ---------------------------------------------------------

        selected_n_estimators, validation_results = (
            select_random_forest_complexity(
                train=train,
                validation=validation,
            )
        )

        # ---------------------------------------------------------
        # FINAL RANDOM FOREST TEST EVALUATION
        # ---------------------------------------------------------

        metrics = evaluate_final_random_forest(
            train=train,
            validation=validation,
            test=test,
            horizon=horizon,
            n_estimators=selected_n_estimators,
        )

        results.append(
            {
                "sku": sku,
                "model": "RANDOM_FOREST",
                "n_estimators": selected_n_estimators,
                "train_observations": len(train),
                "validation_observations": len(
                    validation
                ),
                "test_observations": len(
                    actual
                ),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mape": metrics["mape"],
            }
        )

        print(
            f"{sku}: "
            f"selected Random Forest = "
            f"{selected_n_estimators} trees"
        )

        print(
            validation_results.to_string(
                index=False
            )
        )

        print()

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
        "experiments/results/forecasting_comparison.csv"
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    results = run_forecasting_comparison(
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
        "\nForecasting comparison completed."
    )

    print(
        "\nFinal untouched-test performance:"
    )

    summary = (
        results.groupby("model")[
            ["mae", "rmse", "mape"]
        ]
        .mean()
        .sort_values("mae")
    )

    print(summary)

    print(
        "\nResults by SKU:"
    )

    print(
        results.to_string(
            index=False
        )
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":
    main()
