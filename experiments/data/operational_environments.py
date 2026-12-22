from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.runners.run_five_agent_scenarios import (
    SCENARIOS,
)


TRAIN_DAYS = 255

VALIDATION_DAYS = 54

TEST_DAYS = 56

HISTORY_LENGTH = 7

TOTAL_DAYS = (
    TRAIN_DAYS
    + VALIDATION_DAYS
    + TEST_DAYS
)

TEST_START = (
    TRAIN_DAYS
    + VALIDATION_DAYS
)

HISTORY_COLUMNS = [
    f"sales_lag_{lag}"
    for lag in range(HISTORY_LENGTH, 0, -1)
]

TOPOLOGY_OFFSETS = tuple(
    week * 7 + week % 7
    for week in range(8)
)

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
        "experiments/results/enhanced/synthetic_operations"
    ),

    "m5": Path(
        "data/processed/m5/operations"
    ),
}


def validate_source_data(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    if dataset_name not in DATASET_PATHS:

        raise ValueError(
            "Unsupported dataset."
        )

    required = {
        "date",
        "sku",
        "demand",
        "price",
    }

    if dataset_name == "m5":

        required.update(
            {
                "observed_sales",
                "partition",
            }
        )

    missing = required - set(
        dataframe.columns
    )

    if missing:

        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if dataframe.empty:

        raise ValueError(
            "Dataset cannot be empty."
        )

    data = dataframe.copy()

    if data["sku"].isna().any():

        raise ValueError(
            "Missing SKU identifiers."
        )

    data["sku"] = data["sku"].astype(str)

    if (
        data["sku"].str.strip().eq("").any()
        or data["sku"].str.contains(
            "|",
            regex=False,
        ).any()
    ):

        raise ValueError(
            "Invalid SKU identifiers."
        )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="raise",
    )

    if data["date"].isna().any():

        raise ValueError(
            "Missing observation dates."
        )

    if not (
        data["date"]
        == data["date"].dt.normalize()
    ).all():

        raise ValueError(
            "Daily observations must use calendar dates."
        )

    if data.duplicated(
        ["sku", "date"]
    ).any():

        raise ValueError(
            "Duplicate SKU-date observations."
        )

    data["demand"] = pd.to_numeric(
        data["demand"],
        errors="raise",
    )

    demand = data[
        "demand"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(demand).all()
        or (demand < 0).any()
    ):

        raise ValueError(
            "Sales must be finite and non-negative."
        )

    data["price"] = pd.to_numeric(
        data["price"],
        errors="raise",
    )

    prices = data[
        "price"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):

        raise ValueError(
            "Prices must be finite and positive."
        )

    if dataset_name == "m5":

        observed = pd.to_numeric(
            data["observed_sales"],
            errors="raise",
        ).to_numpy(dtype=float)

        if not np.array_equal(
            demand,
            observed,
        ):

            raise ValueError(
                "M5 demand alias differs from observed sales."
            )

    return (
        data.sort_values(
            ["sku", "date"]
        ).reset_index(drop=True)
    )


def build_operational_environments(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    data = validate_source_data(
        dataframe,
        dataset_name,
    )

    rows = []

    expected_partitions = (
        ["TRAIN"] * TRAIN_DAYS
        + ["VALIDATION"] * VALIDATION_DAYS
        + ["TEST"] * TEST_DAYS
    )

    for sku, group in data.groupby(
        "sku",
        sort=True,
    ):

        ordered = group.reset_index(
            drop=True
        )

        if len(ordered) != TOTAL_DAYS:

            raise ValueError(
                f"{sku} must contain exactly "
                f"{TOTAL_DAYS} observations."
            )

        if not (
            ordered["date"].diff().iloc[1:]
            == pd.Timedelta(days=1)
        ).all():

            raise ValueError(
                f"Non-consecutive dates for {sku}."
            )

        if dataset_name == "m5":

            if (
                ordered["partition"].tolist()
                != expected_partitions
            ):

                raise ValueError(
                    f"Incorrect M5 partition for {sku}."
                )

        for offset in range(TEST_DAYS):

            target_position = (
                TEST_START + offset
            )

            origin_position = (
                target_position - 1
            )

            history = (
                ordered["demand"]
                .iloc[
                    target_position - HISTORY_LENGTH:
                    target_position
                ]
                .astype(float)
                .tolist()
            )

            historical_mean = (
                sum(history)
                / HISTORY_LENGTH
            )

            origin_date = ordered.loc[
                origin_position,
                "date",
            ]

            target_date = ordered.loc[
                target_position,
                "date",
            ]

            history_start = ordered.loc[
                target_position - HISTORY_LENGTH,
                "date",
            ]

            origin_price = float(
                ordered.loc[
                    origin_position,
                    "price",
                ]
            )

            origin_id = (
                f"{dataset_name}|{sku}|"
                f"{target_date.date().isoformat()}"
            )

            lag_values = dict(
                zip(
                    HISTORY_COLUMNS,
                    history,
                )
            )

            for scenario, parameters in (
                SCENARIOS.items()
            ):

                demand_multiplier = float(
                    parameters[
                        "demand_multiplier"
                    ]
                )

                stock_multiplier = float(
                    parameters[
                        "stock_multiplier"
                    ]
                )

                current_stock = (
                    historical_mean
                    * stock_multiplier
                )

                rows.append(
                    {
                        "dataset": dataset_name,

                        "sku": sku,

                        "origin_id": origin_id,

                        "environment_id": (
                            f"{origin_id}|{scenario}"
                        ),

                        "scenario": scenario,

                        "history_start": (
                            history_start.date().isoformat()
                        ),

                        "forecast_origin": (
                            origin_date.date().isoformat()
                        ),

                        "target_date": (
                            target_date.date().isoformat()
                        ),

                        "test_offset": offset,

                        "topology_panel": (
                            offset in TOPOLOGY_OFFSETS
                        ),

                        **lag_values,

                        "base_daily_sales": (
                            historical_mean
                        ),

                        "zero_history": (
                            historical_mean == 0.0
                        ),

                        "demand_multiplier": (
                            demand_multiplier
                        ),

                        "stock_multiplier": (
                            stock_multiplier
                        ),

                        "current_stock": current_stock,

                        "origin_price": origin_price,
                    }
                )

    environments = pd.DataFrame(rows)

    validate_environments(
        environments
    )

    return environments


def validate_environments(
    environments: pd.DataFrame,
) -> None:

    if environments.empty:

        raise ValueError(
            "No operational environments generated."
        )

    if environments[
        "environment_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicate environment identifiers."
        )

    if environments["dataset"].nunique() != 1:

        raise ValueError(
            "Each environment file must represent one dataset."
        )

    expected_rows = (
        environments["sku"].nunique()
        * TEST_DAYS
        * len(SCENARIOS)
    )

    if len(environments) != expected_rows:

        raise ValueError(
            "Incorrect environment count."
        )

    origin_dates = pd.to_datetime(
        environments["forecast_origin"]
    )

    target_dates = pd.to_datetime(
        environments["target_date"]
    )

    history_dates = pd.to_datetime(
        environments["history_start"]
    )

    if not (
        target_dates - origin_dates
        == pd.Timedelta(days=1)
    ).all():

        raise ValueError(
            "Forecast origin must precede target by one day."
        )

    if not (
        origin_dates - history_dates
        == pd.Timedelta(
            days=HISTORY_LENGTH - 1
        )
    ).all():

        raise ValueError(
            "Incorrect historical observation window."
        )

    lag_values = environments[
        HISTORY_COLUMNS
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(lag_values).all()
        or (lag_values < 0).any()
    ):

        raise ValueError(
            "Invalid historical sales values."
        )

    means = lag_values.mean(axis=1)

    if not np.allclose(
        means,
        environments["base_daily_sales"],
        rtol=1e-12,
        atol=1e-12,
    ):

        raise ValueError(
            "Historical mean mismatch."
        )

    if not (
        environments["zero_history"]
        == (means == 0.0)
    ).all():

        raise ValueError(
            "Zero-history indicator mismatch."
        )

    prices = environments[
        "origin_price"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):

        raise ValueError(
            "Invalid origin prices."
        )

    expected_panel = environments[
        "test_offset"
    ].isin(TOPOLOGY_OFFSETS)

    if not (
        environments["topology_panel"]
        == expected_panel
    ).all():

        raise ValueError(
            "Topology panel selection mismatch."
        )

    matched_columns = [
        "dataset",
        "sku",
        "forecast_origin",
        "target_date",
        "history_start",
        "test_offset",
        "base_daily_sales",
        "origin_price",
        "topology_panel",
        *HISTORY_COLUMNS,
    ]

    for _, group in environments.groupby(
        "origin_id",
        sort=False,
    ):

        if (
            len(group) != len(SCENARIOS)

            or set(group["scenario"])
            != set(SCENARIOS)
        ):

            raise ValueError(
                "Incomplete matched scenario environment."
            )

        if not (
            group[matched_columns].nunique(
                dropna=False
            ) == 1
        ).all():

            raise ValueError(
                "Matched scenarios have different base inputs."
            )

    for _, group in environments.groupby(
        "sku",
        sort=False,
    ):

        offsets = set(
            group["test_offset"]
        )

        if offsets != set(
            range(TEST_DAYS)
        ):

            raise ValueError(
                "Incomplete test-period coverage."
            )

    for scenario, parameters in SCENARIOS.items():

        matching = environments[
            environments["scenario"] == scenario
        ]

        for field in (
            "demand_multiplier",
            "stock_multiplier",
        ):

            if not (
                matching[field]
                == parameters[field]
            ).all():

                raise ValueError(
                    f"Scenario parameter mismatch: "
                    f"{scenario}, {field}"
                )

        expected_stock = (
            matching["base_daily_sales"]
            * parameters["stock_multiplier"]
        )

        if not np.allclose(
            matching["current_stock"],
            expected_stock,
            rtol=1e-12,
            atol=1e-12,
        ):

            raise ValueError(
                "Simulated stock mismatch."
            )


def make_workflow_input(
    environment,
) -> dict:

    """
    Convert a validated environment row into the
    common operational input for all configurations.
    """

    history = [
        float(environment[column])

        for column in HISTORY_COLUMNS
    ]

    multiplier = float(
        environment["demand_multiplier"]
    )

    scenario_history = [
        value * multiplier

        for value in history
    ]

    return {
        "request": "Evaluate retail operations",

        "sales_data": scenario_history,

        "inventory_data": {
            "current_stock": float(
                environment["current_stock"]
            ),
        },

        "pricing_data": {
            "current_price": float(
                environment["origin_price"]
            ),
        },
    }


def summarise_environments(
    environments: pd.DataFrame,
) -> pd.DataFrame:

    return (
        environments.groupby(
            "scenario",
            sort=False,
        ).agg(
            environments=(
                "environment_id",
                "count",
            ),

            topology_environments=(
                "topology_panel",
                "sum",
            ),

            zero_history_environments=(
                "zero_history",
                "sum",
            ),

            mean_base_daily_sales=(
                "base_daily_sales",
                "mean",
            ),

            mean_simulated_stock=(
                "current_stock",
                "mean",
            ),
        ).reset_index()
    )


def write_operational_environments(
    environments: pd.DataFrame,
    dataset_name: str,
    source_path: Path,
    output_dir: Path,
) -> dict:

    validate_environments(
        environments
    )

    if set(
        environments["dataset"]
    ) != {dataset_name}:

        raise ValueError(
            "Dataset label mismatch."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel = environments[
        environments["topology_panel"]
    ].copy()

    summary = summarise_environments(
        environments
    )

    outputs = {
        "operational_environments.csv":
            environments,

        "topology_environments.csv":
            panel,

        "environment_summary.csv":
            summary,
    }

    checksums = {}

    for filename, table in outputs.items():

        path = output_dir / filename

        table.to_csv(
            path,
            index=False,
            lineterminator="\n",
        )

        checksums[filename] = (
            calculate_sha256(path)
        )

    manifest = {
        "schema_version": 1,

        "dataset": dataset_name,

        "source_file": source_path.as_posix(),

        "source_sha256": calculate_sha256(
            source_path
        ),

        "series": int(
            environments["sku"].nunique()
        ),

        "source_days_per_series": TOTAL_DAYS,

        "training_days": TRAIN_DAYS,

        "validation_days": VALIDATION_DAYS,

        "test_days": TEST_DAYS,

        "history_length": HISTORY_LENGTH,

        "forecast_horizon_days": 1,

        "base_environments": int(
            environments["origin_id"].nunique()
        ),

        "scenario_environments": len(
            environments
        ),

        "topology_environments": len(
            panel
        ),

        "topology_test_offsets": list(
            TOPOLOGY_OFFSETS
        ),

        "scenario_parameters": SCENARIOS,

        "stock_source":
            "Simulated from unmodified historical mean",

        "price_source":
            "Price on forecast-origin date",

        "target_sales_used_as_input": False,

        "output_checksums": checksums,
    }

    manifest_path = (
        output_dir
        / "environment_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ) + "\n",

        encoding="utf-8",
    )

    return manifest


def execute_experiment(
    dataset_name: str,
) -> None:

    source_path = DATASET_PATHS[
        dataset_name
    ]

    output_dir = OUTPUT_DIRECTORIES[
        dataset_name
    ]

    if dataset_name == "m5":

        from experiments.runners.run_enhanced_forecasting import (
            verify_m5_dataset,
        )

        verify_m5_dataset(
            source_path
        )

    data = pd.read_csv(
        source_path
    )

    environments = build_operational_environments(
        data,
        dataset_name,
    )

    if environments["sku"].nunique() != 10:

        raise ValueError(
            "Paper 5 requires ten product series "
            "for each dataset."
        )

    manifest = write_operational_environments(
        environments,
        dataset_name,
        source_path,
        output_dir,
    )

    print("\n" + "=" * 70)

    print(
        "PAPER 5 - MATCHED OPERATIONAL ENVIRONMENTS"
    )

    print("=" * 70)

    print("Dataset:", dataset_name)

    for key in (
        "series",
        "base_environments",
        "scenario_environments",
        "topology_environments",
        "topology_test_offsets",
    ):

        print(f"{key}: {manifest[key]}")

    print("\nScenario summary:")

    print(
        summarise_environments(
            environments
        ).to_string(index=False)
    )

    print("\nAll environment validations passed.")

    print(
        "Results saved to:",
        output_dir,
    )


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",

        required=True,

        choices=list(DATASET_PATHS),
    )

    arguments = parser.parse_args()

    execute_experiment(
        arguments.dataset
    )


if __name__ == "__main__":

    main()