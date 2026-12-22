from __future__ import annotations

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.data.operational_environments import (
    OUTPUT_DIRECTORIES as ENVIRONMENT_DIRECTORIES,
)

from experiments.runners.run_enhanced_forecasting import (
    OUTPUT_DIRECTORIES as FORECASTING_DIRECTORIES,
)

from experiments.runners.run_enhanced_governance import (
    OUTPUT_DIRECTORIES as GOVERNANCE_DIRECTORIES,
    verify_file_checksum,
)

from experiments.runners.run_enhanced_topology import (
    OUTPUT_DIRECTORIES as TOPOLOGY_DIRECTORIES,
)

from experiments.runners.run_enhanced_statistics import (
    OUTPUT_DIRECTORIES as STATISTICS_DIRECTORIES,
    read_verified_bundle,
)


OUTPUT_DIRECTORIES = {
    "synthetic": Path(
        "experiments/results/enhanced/publication/synthetic"
    ),

    "m5": Path(
        "data/processed/m5/publication/m5"
    ),

    "both": Path(
        "data/processed/m5/publication/combined"
    ),
}


TOPOLOGY_METRICS = (
    "operational_completion_rate_pct",
    "release_rate_pct",
    "recovery_rate_pct",
    "mean_stage_attempts",
    "mean_agent_function_calls",
    "mean_recomputed_successes",
    "mean_operational_node_invocations",
)


def require(condition: bool, message: str) -> None:

    if not condition:
        raise ValueError(message)


def load_report_data(
    dataset_name: str,
) -> dict:

    """
    Load verified experiment and statistical outputs.

    The historical publication directory is never modified.
    """

    specifications = {
        "forecasting": (
            FORECASTING_DIRECTORIES[dataset_name],
            "forecasting_manifest.json",
        ),

        "governance": (
            GOVERNANCE_DIRECTORIES[dataset_name],
            "governance_manifest.json",
        ),

        "topology": (
            TOPOLOGY_DIRECTORIES[dataset_name],
            "topology_manifest.json",
        ),

        "statistics": (
            STATISTICS_DIRECTORIES[dataset_name],
            "statistics_manifest.json",
        ),

        "operational_environments": (
            ENVIRONMENT_DIRECTORIES[dataset_name],
            "environment_manifest.json",
        ),
    }

    manifests = {}

    provenance = {}

    for name, (directory, filename) in (
        specifications.items()
    ):

        manifests[name] = read_verified_bundle(
            directory,
            filename,
            dataset_name,
        )

        path = directory / filename

        provenance[name] = {
            "manifest": path.as_posix(),

            "sha256": calculate_sha256(path),
        }

    statistical_sources = (
        manifests["statistics"]["source_manifests"]
    )

    for name in (
        "forecasting",
        "governance",
        "topology",
        "operational_environments",
    ):

        directory, filename = specifications[name]

        path = directory / filename

        recorded = statistical_sources[name]

        require(
            Path(recorded["manifest"]) == path,
            f"Unexpected statistical source: {name}",
        )

        verify_file_checksum(
            path,
            recorded["sha256"],
            allow_line_ending_equivalence=(
                dataset_name == "synthetic"
            ),
        )

    require(
        manifests["forecasting"]["dataset_sha256"]
        == manifests["operational_environments"][
            "source_sha256"
        ],
        "Forecasting and operational data differ.",
    )

    files = {
        "forecasting_summary": (
            "forecasting",
            "forecast_summary.csv",
        ),

        "forecasting_effects": (
            "statistics",
            "forecasting_effects.csv",
        ),

        "governance_summary": (
            "governance",
            "governance_summary.csv",
        ),

        "governance_scenarios": (
            "governance",
            "governance_scenarios.csv",
        ),

        "topology_summary": (
            "topology",
            "topology_summary.csv",
        ),

        "topology_effects": (
            "statistics",
            "topology_effects.csv",
        ),
    }

    frames = {}

    for name, (source, filename) in files.items():

        directory, _ = specifications[source]

        require(
            filename in manifests[source][
                "output_checksums"
            ],
            f"Unverified publication input: {filename}",
        )

        frame = pd.read_csv(
            directory / filename,
            float_precision="round_trip",
        )

        if "dataset" not in frame.columns:

            frame.insert(
                0,
                "dataset",
                dataset_name,
            )

        require(
            frame["dataset"].eq(dataset_name).all(),
            "Publication dataset mismatch.",
        )

        frames[name] = frame

    expected_counts = {
        "forecasting_summary": 4,
        "forecasting_effects": 6,
        "governance_summary": 4,
        "topology_summary": 44,
        "topology_effects": 275,
    }

    for name, expected in expected_counts.items():

        require(
            len(frames[name]) == expected,
            f"Unexpected publication input count: {name}",
        )

    require(
        frames["topology_summary"][
            "observations"
        ].eq(480).all(),
        "Incorrect topology cell sizes.",
    )

    require(
        frames["forecasting_summary"][
            "test_predictions"
        ].eq(560).all(),
        "Incorrect forecasting coverage.",
    )

    require(
        frames["forecasting_effects"][
            "paired_series"
        ].eq(10).all(),
        "Incorrect matched forecasting coverage.",
    )

    return {
        "dataset": dataset_name,

        "manifests": manifests,

        "provenance": provenance,

        **frames,
    }


def combine_frames(
    datasets: list[dict],
    name: str,
) -> pd.DataFrame:

    return pd.concat(
        [
            dataset[name]
            for dataset in datasets
        ],
        ignore_index=True,
    )


def generate_experimental_design(
    datasets: list[dict],
) -> pd.DataFrame:

    rows = []

    for dataset in datasets:

        manifests = dataset["manifests"]

        environment = manifests[
            "operational_environments"
        ]

        forecasting = dataset[
            "forecasting_summary"
        ]

        governance = manifests["governance"]

        topology = manifests["topology"]

        zero_sales = (
            forecasting["zero_actual_observations"]
            .unique()
        )

        require(
            len(zero_sales) == 1,
            "Models disagree on zero-sales coverage.",
        )

        observations = int(
            forecasting["test_predictions"].iloc[0]
        )

        rows.append(
            {
                "dataset": dataset["dataset"],

                "product_series": environment["series"],

                "days_per_series":
                    environment["source_days_per_series"],

                "total_daily_observations":
                    environment["series"]
                    * environment["source_days_per_series"],

                "training_days":
                    environment["training_days"],

                "validation_days":
                    environment["validation_days"],

                "test_days":
                    environment["test_days"],

                "test_observations_per_model":
                    observations,

                "zero_sales_test_observations":
                    int(zero_sales[0]),

                "zero_sales_test_pct":
                    100.0 * zero_sales[0] / observations,

                "forecast_predictions":
                    manifests["forecasting"][
                        "prediction_count"
                    ],

                "governance_environments":
                    governance["environments"],

                "governance_result_observations":
                    governance["result_observations"],

                "sensitive_environments":
                    governance["sensitive_environments"],

                "topology_environments":
                    topology["environments"],

                "topology_result_observations":
                    topology["result_observations"],
            }
        )

    return pd.DataFrame(rows)


def generate_forecasting_performance(
    datasets: list[dict],
) -> pd.DataFrame:

    frame = combine_frames(
        datasets,
        "forecasting_summary",
    )

    columns = [
        "dataset",
        "model",
        "series",
        "test_predictions",
        "mean_mae",
        "mean_rmse",
        "mean_mase",
        "mean_wape_pct",
        "pooled_wape_pct",
        "mean_mape_positive_pct",
        "mape_observations",
        "mase_defined_series",
    ]

    return (
        frame[columns]
        .sort_values(
            ["dataset", "mean_mase"]
        )
        .reset_index(drop=True)
    )


def generate_forecasting_effects(
    datasets: list[dict],
    metric: str,
) -> pd.DataFrame:

    require(
        metric in ("mase", "mae"),
        "Unsupported forecasting effect metric.",
    )

    frame = combine_frames(
        datasets,
        "forecasting_effects",
    )

    columns = [
        "dataset",
        "metric",
        "reference_model",
        "baseline_model",
        "paired_series",
        "reference_mean",
        "baseline_mean",
        "mean_rf_advantage",
        "bootstrap_lower_95",
        "bootstrap_upper_95",
        "relative_error_reduction_pct",
        "rf_wins",
        "baseline_wins",
        "ties",
    ]

    return (
        frame.loc[
            frame["metric"] == metric,
            columns,
        ]
        .reset_index(drop=True)
    )


def generate_governance_outcomes(
    datasets: list[dict],
) -> pd.DataFrame:

    frame = combine_frames(
        datasets,
        "governance_summary",
    )

    columns = [
        "dataset",
        "condition",
        "environments",
        "approval_required",
        "pending",
        "approved",
        "rejected",
        "released",
        "sensitive_releases",
        "governance_violations",
        "release_rate_pct",
        "violation_rate_all_pct",
        "violation_rate_required_pct",
        "violation_rate_sensitive_releases_pct",
    ]

    return frame[columns].copy()


def validate_pooling(
    topology: pd.DataFrame,
) -> None:

    """
    Pool topology execution counts only when
    the controlled outcomes agree across datasets.

    Approval interrupt counts are deliberately excluded.
    """

    keys = [
        "architecture",
        "recovery_policy",
        "failure_mode",
        "failure_stage",
    ]

    dataset_count = topology[
        "dataset"
    ].nunique()

    require(
        not topology.duplicated(
            ["dataset", *keys]
        ).any(),
        "Duplicate topology summary cells.",
    )

    for _, group in topology.groupby(
        keys,
        sort=False,
    ):

        require(
            len(group) == dataset_count,
            "Missing dataset-specific topology cell.",
        )

        for metric in TOPOLOGY_METRICS:

            values = group[
                metric
            ].to_numpy(dtype=float)

            require(
                np.allclose(
                    values,
                    values[0],
                    equal_nan=True,
                    rtol=1e-12,
                    atol=1e-12,
                ),
                f"Cannot pool differing topology outcomes: "
                f"{metric}",
            )


def generate_factorial_outcomes(
    datasets: list[dict],
) -> pd.DataFrame:

    frame = combine_frames(
        datasets,
        "topology_summary",
    )

    validate_pooling(frame)

    groups = [
        "architecture",
        "recovery_policy",
        "failure_mode",
    ]

    rows = []

    for keys, group in frame.groupby(
        groups,
        sort=False,
    ):

        architecture, policy, failure_mode = keys

        weights = group[
            "observations"
        ].to_numpy(dtype=float)

        row = {
            "datasets": group["dataset"].nunique(),

            "architecture": architecture,

            "recovery_policy": policy,

            "failure_mode": failure_mode,

            "failure_stages": (
                0
                if failure_mode == "NONE"
                else group["failure_stage"].nunique()
            ),

            "observations": int(weights.sum()),
        }

        for metric in TOPOLOGY_METRICS:

            values = group[
                metric
            ].to_numpy(dtype=float)

            valid = np.isfinite(values)

            require(
                valid.all() or not valid.any(),
                "Inconsistent metric availability.",
            )

            row[metric] = (
                float(
                    np.average(
                        values[valid],
                        weights=weights[valid],
                    )
                )

                if valid.any()

                else float("nan")
            )

        row["governance_violations"] = int(
            group["governance_violations"].sum()
        )

        rows.append(row)

    return pd.DataFrame(rows)


def generate_matched_function_call_effects(
    datasets: list[dict],
) -> pd.DataFrame:

    effects = combine_frames(
        datasets,
        "topology_effects",
    )

    effects = effects[
        effects["metric"] == "agent_function_calls"
    ]

    columns = {
        (
            "RECOVERY_POLICY",
            "FIVE_AGENT",
        ): "extra_calls_full_restart_five_agent",

        (
            "RECOVERY_POLICY",
            "SINGLE_AGENT",
        ): "extra_calls_full_restart_single_agent",

        (
            "ARCHITECTURE",
            "STAGE_LOCAL",
        ): "extra_calls_five_agent_stage_local",

        (
            "ARCHITECTURE",
            "FULL_RESTART",
        ): "extra_calls_five_agent_full_restart",

        (
            "INTERACTION",
            "ARCHITECTURE_X_RECOVERY",
        ): "architecture_recovery_interaction",
    }

    rows = []

    for keys, group in effects.groupby(
        ["failure_mode", "failure_stage"],
        sort=False,
    ):

        mode, stage = keys

        row = {
            "failure_mode": mode,

            "failure_stage": stage,
        }

        matched_counts = []

        require(
            not group.duplicated(
                [
                    "dataset",
                    "contrast_type",
                    "stratum",
                ]
            ).any(),
            "Duplicate function-call contrast.",
        )

        for (
            contrast_type,
            stratum,
        ), label in columns.items():

            selected = group[
                (
                    group["contrast_type"]
                    == contrast_type
                )
                & (
                    group["stratum"]
                    == stratum
                )
            ]

            require(
                len(selected) == len(datasets),
                "Missing matched function-call contrast.",
            )

            values = selected[
                "mean_difference"
            ].to_numpy(dtype=float)

            require(
                np.allclose(values, values[0]),
                "Function-call effects differ by dataset.",
            )

            require(
                np.allclose(
                    selected["min_difference"],
                    values,
                )
                and np.allclose(
                    selected["max_difference"],
                    values,
                ),
                "Function-call effects are not constant "
                "within the matched environments.",
            )

            row[label] = float(values[0])

            matched_counts.append(
                int(
                    selected[
                        "matched_environments"
                    ].sum()
                )
            )

        require(
            len(set(matched_counts)) == 1,
            "Inconsistent matched contrast counts.",
        )

        row["matched_environments"] = (
            matched_counts[0]
        )

        rows.append(row)

    return pd.DataFrame(rows)


def build_publication_tables(
    datasets: list[dict],
) -> dict[str, pd.DataFrame]:

    require(
        bool(datasets),
        "At least one dataset is required.",
    )

    names = [
        dataset["dataset"]
        for dataset in datasets
    ]

    require(
        len(names) == len(set(names)),
        "Duplicate publication datasets.",
    )

    tables = {
        "table1_experimental_design.csv":
            generate_experimental_design(datasets),

        "table2_forecasting_performance.csv":
            generate_forecasting_performance(datasets),

        "table3_paired_mase_effects.csv":
            generate_forecasting_effects(
                datasets,
                "mase",
            ),

        "table4_governance_outcomes.csv":
            generate_governance_outcomes(datasets),

        "table5_factorial_topology_outcomes.csv":
            generate_factorial_outcomes(datasets),

        "table6_matched_function_call_effects.csv":
            generate_matched_function_call_effects(
                datasets
            ),

        "tableS1_paired_mae_effects.csv":
            generate_forecasting_effects(
                datasets,
                "mae",
            ),

        "tableS2_governance_by_scenario.csv":
            combine_frames(
                datasets,
                "governance_scenarios",
            ),

        "tableS3_topology_by_failure_stage.csv":
            combine_frames(
                datasets,
                "topology_summary",
            ),

        "tableS4_factorial_effects.csv":
            combine_frames(
                datasets,
                "topology_effects",
            ),
    }

    count = len(datasets)

    expected_counts = {
        "table1_experimental_design.csv": count,

        "table2_forecasting_performance.csv": 4 * count,

        "table3_paired_mase_effects.csv": 3 * count,

        "table4_governance_outcomes.csv": 4 * count,

        "table5_factorial_topology_outcomes.csv": 12,

        "table6_matched_function_call_effects.csv": 11,

        "tableS1_paired_mae_effects.csv": 3 * count,

        "tableS3_topology_by_failure_stage.csv":
            44 * count,

        "tableS4_factorial_effects.csv":
            275 * count,
    }

    for filename, expected in expected_counts.items():

        require(
            len(tables[filename]) == expected,
            f"Unexpected publication table size: {filename}",
        )

    table5 = tables[
        "table5_factorial_topology_outcomes.csv"
    ]

    require(
        table5["observations"].sum()
        == 21120 * count,
        "Incomplete topology publication coverage.",
    )

    return tables


def write_publication_tables(
    tables: dict[str, pd.DataFrame],
    datasets: list[dict],
    output_dir: Path,
) -> dict:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checksums = {}

    for filename, table in tables.items():

        path = output_dir / filename

        table.to_csv(
            path,

            index=False,

            lineterminator="\n",
        )

        checksums[filename] = calculate_sha256(
            path
        )

    manifest = {
        "schema_version": 1,

        "datasets": [
            dataset["dataset"]
            for dataset in datasets
        ],

        "source_manifests": {
            dataset["dataset"]:
                dataset["provenance"]

            for dataset in datasets
        },

        "forecasting_primary_metric": "MASE",

        "forecasting_effect_direction": (
            "Positive values favour Random Forest"
        ),

        "forecasting_intervals": (
            "Exploratory paired series-level "
            "percentile bootstrap intervals"
        ),

        "topology_pooling": (
            "Environment-weighted aggregation "
            "after equality checks across datasets"
        ),

        "topology_recovery_effect_direction": (
            "Full restart minus stage-local recovery"
        ),

        "topology_architecture_effect_direction": (
            "Five-agent minus single-agent"
        ),

        "missing_values": (
            "Undefined or inapplicable metrics "
            "are left blank"
        ),

        "output_rows": {
            filename: len(table)
            for filename, table in tables.items()
        },

        "output_checksums": checksums,
    }

    path = output_dir / "publication_tables_manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    return manifest


def execute_publication(
    selection: str,
) -> None:

    names = (
        ["synthetic", "m5"]
        if selection == "both"
        else [selection]
    )

    datasets = []

    print("=" * 70)
    print("PAPER 5 - ENHANCED PUBLICATION TABLES")
    print("=" * 70)

    for name in names:

        print(f"\nVerifying dataset: {name}")

        datasets.append(
            load_report_data(name)
        )

        print("Source verification passed.")

    tables = build_publication_tables(
        datasets
    )

    output_dir = OUTPUT_DIRECTORIES[
        selection
    ]

    manifest = write_publication_tables(
        tables,

        datasets,

        output_dir,
    )

    print("\nGENERATED PUBLICATION TABLES")

    for filename, count in (
        manifest["output_rows"].items()
    ):

        print(f"{filename}: {count} rows")

    print("\nFORECASTING PERFORMANCE")

    print(
        tables[
            "table2_forecasting_performance.csv"
        ][
            [
                "dataset",
                "model",
                "mean_mae",
                "mean_rmse",
                "mean_mase",
            ]
        ].to_string(index=False)
    )

    print("\nFACTORIAL TOPOLOGY OUTCOMES")

    print(
        tables[
            "table5_factorial_topology_outcomes.csv"
        ][
            [
                "architecture",
                "recovery_policy",
                "failure_mode",
                "observations",
                "release_rate_pct",
                "mean_agent_function_calls",
                "mean_recomputed_successes",
                "mean_operational_node_invocations",
            ]
        ].to_string(index=False)
    )

    print("\nAll publication table validations passed.")

    print(f"Tables saved to: {output_dir}")


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=("synthetic", "m5", "both"),
        default="both",
    )

    args = parser.parse_args()

    execute_publication(
        args.dataset
    )


if __name__ == "__main__":
    main()