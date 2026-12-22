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
    load_verified_environments,
    validate_governance_results,
    verify_file_checksum,
)

from experiments.runners.run_enhanced_topology import (
    OUTPUT_DIRECTORIES as TOPOLOGY_DIRECTORIES,
    validate_topology_results,
)


RANDOM_SEED = 42

BOOTSTRAP_REPLICATIONS = 10_000

CONFIDENCE_LEVEL = 0.95

REFERENCE_MODEL = "RANDOM_FOREST"

BASELINE_MODELS = (
    "NAIVE",
    "MOVING_AVERAGE",
    "SEASONAL_NAIVE",
)

FORECAST_METRICS = (
    "mase",
    "mae",
)

OUTPUT_DIRECTORIES = {
    "synthetic": Path(
        "experiments/results/enhanced/synthetic_statistics"
    ),
    "m5": Path(
        "data/processed/m5/statistics"
    ),
}


def require(condition: bool, message: str) -> None:

    if not condition:
        raise ValueError(message)


def read_verified_bundle(
    directory: Path,
    manifest_name: str,
    dataset_name: str,
) -> dict:

    manifest_path = directory / manifest_name

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    require(
        manifest["dataset"] == dataset_name,
        "Unexpected dataset in result manifest.",
    )

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        verify_file_checksum(
            directory / filename,
            checksum,
            allow_line_ending_equivalence=(
                dataset_name == "synthetic"
            ),
        )

    return manifest


def validate_forecast_inputs(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:

    """
    Reconcile series-level forecasting metrics
    with the original matched prediction records.
    """

    models = {
        REFERENCE_MODEL,
        *BASELINE_MODELS,
    }

    require(
        metrics["sku"].nunique() == 10,
        "Expected ten forecasting series.",
    )

    require(
        len(metrics) == 40,
        "Expected forty series-model metric records.",
    )

    require(
        len(predictions) == 2240,
        "Incorrect forecast prediction count.",
    )

    require(
        set(metrics["model"]) == models
        and set(predictions["model"]) == models,
        "Unexpected forecasting models.",
    )

    require(
        not metrics.duplicated(
            ["sku", "model"]
        ).any(),
        "Duplicate forecasting metric records.",
    )

    require(
        not predictions.duplicated(
            ["sku", "model", "target_date"]
        ).any(),
        "Duplicate forecast predictions.",
    )

    require(
        predictions.groupby(
            ["sku", "model"]
        ).size().eq(56).all(),
        "Incorrect rolling test horizon.",
    )

    paired = predictions.groupby(
        ["sku", "target_date"]
    )

    require(
        paired["model"].nunique().eq(4).all(),
        "Incomplete matched forecasts.",
    )

    require(
        paired["actual"].nunique().eq(1).all(),
        "Actual sales differ between matched models.",
    )

    require(
        paired["forecast_origin"].nunique().eq(1).all(),
        "Forecast origins differ.",
    )

    require(
        (
            pd.to_datetime(predictions["target_date"])
            - pd.to_datetime(
                predictions["forecast_origin"]
            )
        ).eq(pd.Timedelta(days=1)).all(),
        "Forecast horizon mismatch.",
    )

    require(
        np.isfinite(
            predictions[["actual", "predicted"]]
            .to_numpy(dtype=float)
        ).all(),
        "Non-finite forecast values.",
    )

    absolute_errors = predictions.assign(
        absolute_error=(
            predictions["actual"]
            - predictions["predicted"]
        ).abs()
    )

    calculated = (
        absolute_errors.groupby(
            ["sku", "model"]
        )["absolute_error"]
        .mean()
        .rename("calculated_mae")
        .reset_index()
    )

    matched = metrics.merge(
        calculated,
        on=["sku", "model"],
        how="outer",
        validate="one_to_one",
    )

    require(
        len(matched) == 40,
        "Metric and prediction coverage differs.",
    )

    require(
        np.allclose(
            matched["mae"],
            matched["calculated_mae"],
            rtol=1e-10,
            atol=1e-12,
        ),
        "MAE reconciliation failed.",
    )

    require(
        np.isfinite(matched["mase_scale"]).all()
        and matched["mase_scale"].gt(0).all(),
        "MASE comparison requires positive scales.",
    )

    require(
        matched.groupby("sku")["mase_scale"]
        .nunique().eq(1).all(),
        "MASE scale differs between matched models.",
    )

    calculated_mase = (
        matched["calculated_mae"]
        / matched["mase_scale"]
    )

    require(
        np.allclose(
            matched["mase"],
            calculated_mase,
            rtol=1e-10,
            atol=1e-12,
        ),
        "MASE reconciliation failed.",
    )


def calculate_forecasting_effects(
    metrics: pd.DataFrame,
    replications: int = BOOTSTRAP_REPLICATIONS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Paired comparisons of Random Forest against
    all three baseline models.

    Positive differences favour Random Forest.

    Bootstrap unit: complete product series.
    """

    require(
        type(replications) is int
        and replications > 0,
        "Bootstrap replications must be positive.",
    )

    require(
        metrics["dataset"].nunique() == 1,
        "Analyse one dataset at a time.",
    )

    require(
        not metrics.duplicated(
            ["sku", "model"]
        ).any(),
        "Duplicate series-model observations.",
    )

    dataset_name = metrics["dataset"].iloc[0]

    rows = []
    series_rows = []

    rng = np.random.default_rng(seed)

    series_count = metrics["sku"].nunique()

    require(
        series_count >= 2,
        "At least two paired series are required.",
    )

    sample_indices = rng.integers(
        low=0,
        high=series_count,
        size=(replications, series_count),
    )

    for metric in FORECAST_METRICS:

        paired = (
            metrics.pivot(
                index="sku",
                columns="model",
                values=metric,
            )
            .sort_index()
        )

        require(
            set(paired.columns) == {
                REFERENCE_MODEL,
                *BASELINE_MODELS,
            },
            "Incomplete forecasting model coverage.",
        )

        require(
            np.isfinite(
                paired.to_numpy(dtype=float)
            ).all(),
            "Missing or undefined paired metric.",
        )

        require(
            paired.ge(0).all().all(),
            "Negative forecasting error metric.",
        )

        reference = paired[
            REFERENCE_MODEL
        ].to_numpy(dtype=float)

        for baseline in BASELINE_MODELS:

            baseline_values = paired[
                baseline
            ].to_numpy(dtype=float)

            differences = (
                baseline_values - reference
            )

            mean_difference = float(
                differences.mean()
            )

            bootstrap_means = (
                differences[sample_indices]
                .mean(axis=1)
            )

            alpha = 1.0 - CONFIDENCE_LEVEL

            lower, upper = np.quantile(
                bootstrap_means,
                [
                    alpha / 2,
                    1.0 - alpha / 2,
                ],
            )

            baseline_mean = float(
                baseline_values.mean()
            )

            reduction = (
                100.0
                * mean_difference
                / baseline_mean

                if baseline_mean > 0

                else float("nan")
            )

            ties = np.isclose(
                differences,
                0.0,
                rtol=0.0,
                atol=1e-12,
            )

            rf_wins = (
                (differences > 0) & ~ties
            )

            baseline_wins = (
                (differences < 0) & ~ties
            )

            rows.append(
                {
                    "dataset": dataset_name,

                    "metric": metric,

                    "reference_model": REFERENCE_MODEL,

                    "baseline_model": baseline,

                    "paired_series": series_count,

                    "reference_mean": float(
                        reference.mean()
                    ),

                    "baseline_mean": baseline_mean,

                    "mean_rf_advantage": mean_difference,

                    "median_rf_advantage": float(
                        np.median(differences)
                    ),

                    "bootstrap_lower_95": float(lower),

                    "bootstrap_upper_95": float(upper),

                    "relative_error_reduction_pct":
                        reduction,

                    "rf_wins": int(
                        rf_wins.sum()
                    ),

                    "baseline_wins": int(
                        baseline_wins.sum()
                    ),

                    "ties": int(ties.sum()),

                    "bootstrap_replications": replications,

                    "bootstrap_seed": seed,
                }
            )

            for index, sku in enumerate(paired.index):

                series_rows.append(
                    {
                        "dataset": dataset_name,

                        "sku": sku,

                        "metric": metric,

                        "reference_model":
                            REFERENCE_MODEL,

                        "baseline_model": baseline,

                        "reference_value":
                            reference[index],

                        "baseline_value":
                            baseline_values[index],

                        "rf_advantage":
                            differences[index],
                    }
                )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(series_rows),
    )


def calculate_governance_effects(
    results: pd.DataFrame,
) -> pd.DataFrame:

    """
    Exact matched governance contrasts.

    Difference = comparison rate - reference rate.
    All differences are percentage points.
    """

    validate_governance_results(
        results,
        results["environment_id"].nunique(),
    )

    dataset_name = results["dataset"].iloc[0]

    rows = []

    scenario_groups = [
        ("ALL", results),
        *list(
            results.groupby(
                "scenario",
                sort=False,
            )
        ),
    ]

    for scenario, group in scenario_groups:

        sensitive = group[
            group["approval_required"]
        ]

        contrasts = [
            (
                "ALL_ENVIRONMENTS",
                "DISABLED",
                "ENFORCED_INITIAL",
                group,
            ),
            (
                "APPROVAL_REQUIRED",
                "DISABLED",
                "ENFORCED_INITIAL",
                sensitive,
            ),
            (
                "APPROVAL_REQUIRED",
                "ENFORCED_APPROVE",
                "ENFORCED_REJECT",
                sensitive,
            ),
        ]

        for scope, comparison, reference, eligible in contrasts:

            if eligible.empty:
                continue

            selected = eligible[
                eligible["condition"].isin(
                    [comparison, reference]
                )
            ]

            for metric in (
                "released",
                "sensitive_release",
                "governance_violation",
            ):

                paired = selected.pivot(
                    index="environment_id",
                    columns="condition",
                    values=metric,
                )

                require(
                    set(paired.columns) == {
                        comparison,
                        reference,
                    }
                    and not paired.isna().any().any(),
                    "Incomplete matched governance contrast.",
                )

                a = paired[
                    comparison
                ].astype(float)

                b = paired[
                    reference
                ].astype(float)

                differences = (
                    100.0 * (a - b)
                )

                rows.append(
                    {
                        "dataset": dataset_name,

                        "scenario": scenario,

                        "scope": scope,

                        "comparison": comparison,

                        "reference": reference,

                        "metric": metric,

                        "matched_environments":
                            len(paired),

                        "comparison_events":
                            int(a.sum()),

                        "reference_events":
                            int(b.sum()),

                        "comparison_rate_pct":
                            100.0 * a.mean(),

                        "reference_rate_pct":
                            100.0 * b.mean(),

                        "difference_pp":
                            differences.mean(),

                        "increased_outcomes":
                            int(
                                (differences > 0).sum()
                            ),

                        "decreased_outcomes":
                            int(
                                (differences < 0).sum()
                            ),

                        "unchanged_outcomes":
                            int(
                                (differences == 0).sum()
                            ),
                    }
                )

    return pd.DataFrame(rows)


def calculate_topology_effects(
    results: pd.DataFrame,
) -> pd.DataFrame:

    """
    Exact factorial contrasts.

    Recovery-policy contrast:
        FULL_RESTART minus STAGE_LOCAL.

    Topology contrast:
        FIVE_AGENT minus SINGLE_AGENT.

    Interaction:
        Policy contrast in FIVE_AGENT minus
        policy contrast in SINGLE_AGENT.
    """

    rows = []

    metrics = (
        "stage_attempts",
        "agent_function_calls",
        "recomputed_successes",
        "operational_node_invocations",
        "released",
    )

    grouping = [
        "dataset",
        "failure_mode",
        "failure_stage",
    ]

    expected_configurations = {
        ("FIVE_AGENT", "STAGE_LOCAL"),
        ("FIVE_AGENT", "FULL_RESTART"),
        ("SINGLE_AGENT", "STAGE_LOCAL"),
        ("SINGLE_AGENT", "FULL_RESTART"),
    }

    for keys, group in results.groupby(
        grouping,
        sort=False,
    ):

        dataset, failure_mode, failure_stage = keys

        for metric in metrics:

            paired = group.pivot(
                index="environment_id",
                columns=[
                    "architecture",
                    "recovery_policy",
                ],
                values=metric,
            )

            require(
                set(paired.columns)
                == expected_configurations,
                "Incomplete factorial contrast.",
            )

            require(
                not paired.isna().any().any(),
                "Missing matched topology outcomes.",
            )

            paired = paired.astype(float)

            unit = "count"

            if metric == "released":

                paired = paired * 100.0

                unit = "percentage_points"

            five_local = paired[
                ("FIVE_AGENT", "STAGE_LOCAL")
            ]

            five_restart = paired[
                ("FIVE_AGENT", "FULL_RESTART")
            ]

            single_local = paired[
                ("SINGLE_AGENT", "STAGE_LOCAL")
            ]

            single_restart = paired[
                ("SINGLE_AGENT", "FULL_RESTART")
            ]

            five_policy = (
                five_restart - five_local
            )

            single_policy = (
                single_restart - single_local
            )

            contrasts = [
                (
                    "RECOVERY_POLICY",
                    "FIVE_AGENT",
                    "FULL_RESTART",
                    "STAGE_LOCAL",
                    five_restart,
                    five_local,
                ),
                (
                    "RECOVERY_POLICY",
                    "SINGLE_AGENT",
                    "FULL_RESTART",
                    "STAGE_LOCAL",
                    single_restart,
                    single_local,
                ),
                (
                    "ARCHITECTURE",
                    "STAGE_LOCAL",
                    "FIVE_AGENT",
                    "SINGLE_AGENT",
                    five_local,
                    single_local,
                ),
                (
                    "ARCHITECTURE",
                    "FULL_RESTART",
                    "FIVE_AGENT",
                    "SINGLE_AGENT",
                    five_restart,
                    single_restart,
                ),
                (
                    "INTERACTION",
                    "ARCHITECTURE_X_RECOVERY",
                    "FIVE_AGENT_POLICY_EFFECT",
                    "SINGLE_AGENT_POLICY_EFFECT",
                    five_policy,
                    single_policy,
                ),
            ]

            for (
                contrast_type,
                stratum,
                comparison,
                reference,
                a,
                b,
            ) in contrasts:

                differences = a - b

                rows.append(
                    {
                        "dataset": dataset,

                        "failure_mode": failure_mode,

                        "failure_stage": failure_stage,

                        "metric": metric,

                        "unit": unit,

                        "contrast_type": contrast_type,

                        "stratum": stratum,

                        "comparison": comparison,

                        "reference": reference,

                        "matched_environments":
                            len(paired),

                        "comparison_mean":
                            a.mean(),

                        "reference_mean":
                            b.mean(),

                        "mean_difference":
                            differences.mean(),

                        "median_difference":
                            differences.median(),

                        "min_difference":
                            differences.min(),

                        "max_difference":
                            differences.max(),

                        "nonzero_differences":
                            int(
                                differences.ne(0).sum()
                            ),
                    }
                )

    return pd.DataFrame(rows)


def write_statistics(
    dataset_name: str,
    tables: dict[str, pd.DataFrame],
    source_metadata: dict,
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

        "dataset": dataset_name,

        "source_manifests": source_metadata,

        "primary_forecasting_metric": "MASE",

        "secondary_forecasting_metric": "MAE",

        "forecasting_comparisons": (
            "Random Forest against all three fixed baselines"
        ),

        "bootstrap_unit": "Complete product series",

        "bootstrap_replications": BOOTSTRAP_REPLICATIONS,

        "bootstrap_seed": RANDOM_SEED,

        "interval_method": "Exploratory paired percentile bootstrap",

        "interval_level": CONFIDENCE_LEVEL,

        "governance_analysis": "Exact matched contrasts",

        "topology_analysis": "Exact matched factorial contrasts",

        "hypothesis_tests_performed": False,

        "output_rows": {
            filename: len(table)
            for filename, table in tables.items()
        },

        "output_checksums": checksums,
    }

    path = output_dir / "statistics_manifest.json"

    path.write_text(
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

    print("=" * 70)
    print("PAPER 5 - MATCHED STATISTICAL ANALYSIS")
    print("=" * 70)
    print(f"Dataset: {dataset_name}")

    forecasting_dir = FORECASTING_DIRECTORIES[
        dataset_name
    ]

    governance_dir = GOVERNANCE_DIRECTORIES[
        dataset_name
    ]

    topology_dir = TOPOLOGY_DIRECTORIES[
        dataset_name
    ]

    environment_dir = ENVIRONMENT_DIRECTORIES[
        dataset_name
    ]

    specifications = {
        "forecasting": (
            forecasting_dir,
            "forecasting_manifest.json",
        ),
        "governance": (
            governance_dir,
            "governance_manifest.json",
        ),
        "topology": (
            topology_dir,
            "topology_manifest.json",
        ),
    }

    manifests = {
        name: read_verified_bundle(
            directory,
            filename,
            dataset_name,
        )
        for name, (directory, filename)
        in specifications.items()
    }

    environment_manifest_path = (
        environment_dir
        / "environment_manifest.json"
    )

    environment_manifest = json.loads(
        environment_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    require(
        manifests["forecasting"]["dataset_sha256"]
        == environment_manifest["source_sha256"],
        "Forecasting and operational datasets differ.",
    )

    for name in ("governance", "topology"):

        verify_file_checksum(
            environment_manifest_path,

            manifests[name]["source"][
                "environment_manifest_sha256"
            ],

            allow_line_ending_equivalence=(
                dataset_name == "synthetic"
            ),
        )

    print("Source manifest verification passed.")

    forecast_metrics = pd.read_csv(
        forecasting_dir / "forecast_metrics.csv",
        float_precision="round_trip",
    )

    forecast_predictions = pd.read_csv(
        forecasting_dir / "forecast_predictions.csv",
        float_precision="round_trip",
    )

    governance_results = pd.read_csv(
        governance_dir / "governance_raw.csv",
        float_precision="round_trip",
    )

    topology_results = pd.read_csv(
        topology_dir / "topology_raw.csv",
        float_precision="round_trip",
        low_memory=False,
    )

    for frame in (
        forecast_metrics,
        forecast_predictions,
        governance_results,
        topology_results,
    ):

        require(
            frame["dataset"].eq(dataset_name).all(),
            "Unexpected dataset in experiment records.",
        )

    require(
        len(forecast_predictions)
        == manifests["forecasting"]["prediction_count"],
        "Forecast manifest count mismatch.",
    )

    require(
        len(governance_results)
        == manifests["governance"]["result_observations"],
        "Governance manifest count mismatch.",
    )

    require(
        len(topology_results)
        == manifests["topology"]["result_observations"],
        "Topology manifest count mismatch.",
    )

    validate_forecast_inputs(
        forecast_metrics,
        forecast_predictions,
    )

    validate_governance_results(
        governance_results,
        expected_environments=3360,
    )

    panel, _ = load_verified_environments(
        dataset_name,
        panel_only=True,
    )

    validate_topology_results(
        topology_results,
        panel,
    )

    print("Experimental input validation passed.")

    forecast_effects, series_effects = (
        calculate_forecasting_effects(
            forecast_metrics
        )
    )

    governance_effects = (
        calculate_governance_effects(
            governance_results
        )
    )

    topology_effects = (
        calculate_topology_effects(
            topology_results
        )
    )

    require(
        len(forecast_effects) == 6,
        "Incorrect forecasting contrast count.",
    )

    require(
        len(series_effects) == 60,
        "Incorrect paired series effect count.",
    )

    require(
        len(topology_effects) == 275,
        "Incorrect factorial contrast count.",
    )

    tables = {
        "forecasting_effects.csv":
            forecast_effects,

        "forecasting_series_effects.csv":
            series_effects,

        "governance_effects.csv":
            governance_effects,

        "topology_effects.csv":
            topology_effects,
    }

    source_metadata = {
        name: {
            "manifest": (
                directory / filename
            ).as_posix(),

            "sha256": calculate_sha256(
                directory / filename
            ),
        }
        for name, (directory, filename)
        in specifications.items()
    }

    source_metadata["operational_environments"] = {
        "manifest": (
            environment_manifest_path.as_posix()
        ),

        "sha256": calculate_sha256(
            environment_manifest_path
        ),
    }

    output_dir = OUTPUT_DIRECTORIES[
        dataset_name
    ]

    manifest = write_statistics(
        dataset_name=dataset_name,

        tables=tables,

        source_metadata=source_metadata,

        output_dir=output_dir,
    )

    print("\nPAIRED FORECASTING EFFECTS")

    print(
        forecast_effects[
            [
                "metric",
                "baseline_model",
                "paired_series",
                "mean_rf_advantage",
                "bootstrap_lower_95",
                "bootstrap_upper_95",
                "relative_error_reduction_pct",
                "rf_wins",
                "baseline_wins",
            ]
        ].to_string(index=False)
    )

    print("\nMATCHED GOVERNANCE EFFECTS")

    selected_governance = governance_effects[
        (governance_effects["scenario"] == "ALL")
        & (
            governance_effects["metric"]
            == "governance_violation"
        )
    ]

    print(
        selected_governance[
            [
                "scope",
                "comparison",
                "reference",
                "matched_environments",
                "difference_pp",
            ]
        ].to_string(index=False)
    )

    print("\nSELECTED TOPOLOGY EFFECTS")

    selected_topology = topology_effects[
        (
            topology_effects["failure_mode"]
            == "TRANSIENT"
        )
        & (
            topology_effects["failure_stage"]
            == "procurement"
        )
        & (
            topology_effects["metric"]
            == "agent_function_calls"
        )
    ]

    print(
        selected_topology[
            [
                "contrast_type",
                "stratum",
                "matched_environments",
                "mean_difference",
                "min_difference",
                "max_difference",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT ROW COUNTS")

    for filename, count in (
        manifest["output_rows"].items()
    ):

        print(f"{filename}: {count}")

    print("\nAll statistical validations passed.")

    print(f"Results saved to: {output_dir}")


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=("synthetic", "m5"),
        required=True,
    )

    args = parser.parse_args()

    execute_experiment(args.dataset)


if __name__ == "__main__":
    main()