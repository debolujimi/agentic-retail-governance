from __future__ import annotations

import argparse
import json

from dataclasses import asdict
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

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.metrics.enhanced_forecasting_metrics import (
    evaluate_enhanced_forecast,
)

from experiments.runners import (
    run_forecasting_comparison as comparison,
)


SEASON_LENGTH = 7

DATASET_PATHS = {
    "synthetic": Path(
        "experiments/data/retail_demand.csv"
    ),
    "m5": Path(
        "data/processed/m5/retail_sales_sample.csv"
    ),
}

OUTPUT_DIRECTORIES = {
    "synthetic": Path(
        "experiments/results/enhanced/synthetic_forecasting"
    ),
    "m5": Path(
        "data/processed/m5/forecasting"
    ),
}


def verify_m5_dataset(
    dataset_path: Path,
) -> None:

    root = dataset_path.parent

    preparation_path = (
        root / "m5_preparation_manifest.json"
    )

    sampling_path = (
        root / "m5_sampling_manifest.json"
    )

    manifest = json.loads(
        preparation_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        calculate_sha256(dataset_path)
        != manifest["prepared_dataset_sha256"]
    ):

        raise ValueError(
            "Prepared M5 dataset integrity check failed."
        )

    if (
        calculate_sha256(sampling_path)
        != manifest["sampling_manifest_sha256"]
    ):

        raise ValueError(
            "M5 sampling manifest integrity check failed."
        )


def run_enhanced_forecasting(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
    dataset_name: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    if dataset_name not in DATASET_PATHS:

        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    if dataframe.empty:

        raise ValueError(
            "Dataset cannot be empty."
        )

    config.validate()

    if (
        dataset_name == "m5"
        and "partition" not in dataframe.columns
    ):

        raise ValueError(
            "M5 dataset requires recorded partitions."
        )

    metrics_rows = []
    prediction_rows = []
    validation_rows = []

    for sku, demand in comparison.iter_sku_demand(
        dataframe
    ):

        ordered = dataframe[
            dataframe["sku"] == sku
        ].copy()

        ordered["date"] = pd.to_datetime(
            ordered["date"]
        )

        ordered = ordered.sort_values(
            "date"
        ).reset_index(drop=True)

        if not (
            ordered["date"].diff().iloc[1:]
            == pd.Timedelta(days=1)
        ).all():

            raise ValueError(
                f"Non-consecutive daily dates for {sku}."
            )

        train, validation, test = (
            comparison.split_demand(
                demand,
                config,
            )
        )

        if dataset_name == "m5":

            expected_partitions = (
                ["TRAIN"] * len(train)
                + ["VALIDATION"] * len(validation)
                + ["TEST"] * len(test)
            )

            if (
                ordered["partition"].tolist()
                != expected_partitions
            ):

                raise ValueError(
                    f"M5 partition mismatch for {sku}."
                )

        history = train + validation

        test_start = len(history)

        predictors = {
            "NAIVE": lambda observed:
                naive_forecast(
                    observed,
                    1,
                )[0],

            "MOVING_AVERAGE": lambda observed:
                moving_average_forecast(
                    observed,
                    1,
                    window=SEASON_LENGTH,
                )[0],

            "SEASONAL_NAIVE": lambda observed:
                seasonal_naive_forecast(
                    observed,
                    1,
                    season_length=SEASON_LENGTH,
                )[0],
        }

        selected, validation_results = (
            comparison.select_random_forest_complexity(
                train=train,
                validation=validation,
                random_state=config.random_seed,
            )
        )

        for candidate in (
            validation_results.itertuples(index=False)
        ):

            validation_rows.append(
                {
                    "dataset": dataset_name,
                    "sku": sku,
                    "n_estimators": int(
                        candidate.n_estimators
                    ),
                    "validation_mae": candidate.mae,
                    "validation_rmse": candidate.rmse,
                    "selected": (
                        int(candidate.n_estimators)
                        == selected
                    ),
                }
            )

        forest = comparison.MLForecaster(
            n_estimators=selected,
            random_state=config.random_seed,
        )

        forest.fit(
            pd.Series(history, dtype=float)
        )

        predictors["RANDOM_FOREST"] = (
            forest.predict_next
        )

        for model_name, predictor in predictors.items():

            predictions = (
                comparison.rolling_one_step_forecasts(
                    initial_history=history,
                    actual=test,
                    predict_next=predictor,
                )
            )

            metrics = evaluate_enhanced_forecast(
                actual=test,
                predicted=predictions,
                history=history,
                season_length=SEASON_LENGTH,
            )

            n_estimators = (
                selected
                if model_name == "RANDOM_FOREST"
                else None
            )

            metrics_rows.append(
                {
                    "dataset": dataset_name,
                    "sku": sku,
                    "model": model_name,
                    "n_estimators": n_estimators,
                    "train_observations": len(train),
                    "validation_observations": len(validation),
                    **asdict(metrics),
                }
            )

            for offset, (actual, predicted) in enumerate(
                zip(test, predictions)
            ):

                position = test_start + offset

                origin_date = ordered.loc[
                    position - 1,
                    "date",
                ]

                target_date = ordered.loc[
                    position,
                    "date",
                ]

                prediction_rows.append(
                    {
                        "dataset": dataset_name,
                        "sku": sku,
                        "model": model_name,
                        "forecast_origin": str(
                            origin_date.date()
                        ),
                        "target_date": str(
                            target_date.date()
                        ),
                        "forecast_step": 1,
                        "actual": float(actual),
                        "predicted": float(predicted),
                        "error": float(
                            actual - predicted
                        ),
                        "n_estimators": n_estimators,
                    }
                )

        print(
            f"{dataset_name} | {sku} | "
            f"{selected} trees | "
            f"{len(test)} test observations"
        )

    return (
        pd.DataFrame(metrics_rows),
        pd.DataFrame(prediction_rows),
        pd.DataFrame(validation_rows),
    )


def summarise_forecasting(
    metrics: pd.DataFrame,
) -> pd.DataFrame:

    summaries = []

    for model, group in metrics.groupby("model"):

        actual_total = group["actual_total"].sum()

        pooled_wape = (
            group["absolute_error_sum"].sum()
            / actual_total
            * 100
            if actual_total > 0
            else float("nan")
        )

        summaries.append(
            {
                "model": model,
                "series": group["sku"].nunique(),
                "test_predictions": int(
                    group["test_observations"].sum()
                ),
                "mean_mae": group["mae"].mean(),
                "mean_rmse": group["rmse"].mean(),
                "mean_mase": group["mase"].mean(),
                "mean_wape_pct": group["wape_pct"].mean(),
                "pooled_wape_pct": pooled_wape,
                "mean_mape_positive_pct": (
                    group["mape_positive_pct"].mean()
                ),
                "zero_actual_observations": int(
                    group["zero_actual_observations"].sum()
                ),
                "mape_observations": int(
                    group["mape_observations"].sum()
                ),
                "mase_defined_series": int(
                    group["mase"].notna().sum()
                ),
                "wape_defined_series": int(
                    group["wape_pct"].notna().sum()
                ),
                "mape_defined_series": int(
                    group["mape_positive_pct"].notna().sum()
                ),
            }
        )

    return (
        pd.DataFrame(summaries)
        .sort_values("mean_mase")
        .reset_index(drop=True)
    )


def execute_experiment(
    dataset_name: str,
) -> None:

    config = ExperimentConfig()

    dataset_path = DATASET_PATHS[dataset_name]

    output_dir = OUTPUT_DIRECTORIES[dataset_name]

    if dataset_name == "m5":

        verify_m5_dataset(dataset_path)

    dataframe = pd.read_csv(dataset_path)

    (
        metrics,
        predictions,
        validation,
    ) = run_enhanced_forecasting(
        dataframe=dataframe,
        config=config,
        dataset_name=dataset_name,
    )

    summary = summarise_forecasting(metrics)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "forecast_metrics.csv": metrics,
        "forecast_predictions.csv": predictions,
        "validation_results.csv": validation,
        "forecast_summary.csv": summary,
    }

    checksums = {}

    for filename, table in outputs.items():

        path = output_dir / filename

        table.to_csv(
            path,
            index=False,
        )

        checksums[filename] = (
            calculate_sha256(path)
        )

    manifest = {
        "dataset": dataset_name,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": calculate_sha256(
            dataset_path
        ),
        "random_seed": config.random_seed,
        "train_ratio": config.train_ratio,
        "validation_ratio": config.validation_ratio,
        "test_ratio": config.test_ratio,
        "season_length": SEASON_LENGTH,
        "evaluation": "rolling one-step-ahead",
        "primary_comparison_metric": "mean_mase",
        "selection_metric": "validation_mae",
        "validation_tie_breakers": [
            "validation_rmse",
            "n_estimators",
        ],
        "prediction_count": len(predictions),
        "output_checksums": checksums,
    }

    (
        output_dir / "forecasting_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\nENHANCED FORECASTING SUMMARY")

    print(
        summary[
            [
                "model",
                "test_predictions",
                "mean_mae",
                "mean_rmse",
                "mean_mase",
                "mean_wape_pct",
                "mean_mape_positive_pct",
            ]
        ].to_string(index=False)
    )

    print(
        "\nIndividual predictions:",
        len(predictions),
    )

    print(
        f"\nResults saved to: {output_dir}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Enhanced synthetic and M5 forecasting evaluation"
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["synthetic", "m5"],
    )

    args = parser.parse_args()

    execute_experiment(
        args.dataset
    )


if __name__ == "__main__":
    main()