from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.configs.experiment_config import (
    ExperimentConfig,
)

from experiments.models.ml_forecaster import (
    MLForecaster,
)

from experiments.runners.run_forecasting_comparison import (
    RANDOM_FOREST_CANDIDATES,
    evaluate_final_random_forest,
    iter_sku_demand,
    rolling_one_step_forecasts,
    select_random_forest_complexity,
    split_demand,
)


MODEL_CANDIDATES = RANDOM_FOREST_CANDIDATES


def _rolling_forecast(
    model: MLForecaster,
    training_history: list[float],
    actual: list[float],
) -> list[float]:

    return rolling_one_step_forecasts(
        initial_history=training_history,
        actual=actual,
        predict_next=model.predict_next,
    )


def _split_demand(
    demand: list[float],
    config: ExperimentConfig,
) -> tuple[list[float], list[float], list[float]]:

    return split_demand(
        demand,
        config,
    )


def _select_model(
    train: list[float],
    validation: list[float],
    random_state: int,
) -> int:

    selected, _ = select_random_forest_complexity(
        train=train,
        validation=validation,
        random_state=random_state,
    )

    return selected


def run_ml_experiment(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:

    config.validate()

    results = []

    for sku, demand in iter_sku_demand(dataframe):

        train, validation, test = _split_demand(
            demand=demand,
            config=config,
        )

        selected_estimators = _select_model(
            train=train,
            validation=validation,
            random_state=config.random_seed,
        )

        # Evaluate the complete test partition.
        horizon = len(test)

        metrics = evaluate_final_random_forest(
            train=train,
            validation=validation,
            test=test,
            horizon=horizon,
            n_estimators=selected_estimators,
            random_state=config.random_seed,
        )

        results.append(
            {
                "sku": sku,
                "model": "RANDOM_FOREST",
                "n_estimators": selected_estimators,
                "train_observations": len(train),
                "validation_observations": len(validation),
                "test_observations": horizon,
                **metrics,
            }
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
        "experiments/results/enhanced/ml_results.csv"
    )

    dataframe = pd.read_csv(dataset_path)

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

    print("\nCorrected ML experiment completed.")

    print("\nMean per-SKU test performance:")

    print(
        results[
            ["mae", "rmse", "mape"]
        ].mean()
    )

    print("\nSelected model complexity:")

    print(
        results[
            ["sku", "n_estimators"]
        ].to_string(index=False)
    )

    print("\nResults by SKU:")

    print(
        results.to_string(index=False)
    )

    print(
        "\nTotal out-of-sample forecasts:",
        results["test_observations"].sum(),
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()