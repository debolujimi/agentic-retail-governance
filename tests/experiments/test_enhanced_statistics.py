from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.runners.run_enhanced_governance import (
    build_threshold_environments,
    run_governance_experiment,
)

from experiments.runners.run_enhanced_topology import (
    run_topology_experiment,
)

from experiments.runners.run_enhanced_statistics import (
    calculate_forecasting_effects,
    calculate_governance_effects,
    calculate_topology_effects,
    validate_forecast_inputs,
    write_statistics,
    read_verified_bundle,
)


@pytest.fixture
def forecasting_metrics():

    rows = []

    for index in range(3):

        for model, offset in (
            ("RANDOM_FOREST", 0.0),
            ("NAIVE", 2.0),
            ("MOVING_AVERAGE", 1.0),
            ("SEASONAL_NAIVE", 0.5),
        ):

            rows.append(
                {
                    "dataset": "synthetic",

                    "sku": f"SKU-{index}",

                    "model": model,

                    "mae": 2.0 + index + offset,

                    "mase": 1.0 + offset / 2.0,
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def matched_forecasts():

    rows = []

    dates = pd.date_range(
        "2024-01-01",
        periods=56,
    )

    models = {
        "RANDOM_FOREST": 1.0,
        "NAIVE": 3.0,
        "MOVING_AVERAGE": 2.0,
        "SEASONAL_NAIVE": 1.5,
    }

    for index in range(10):

        for model, error in models.items():

            for date in dates:

                rows.append(
                    {
                        "dataset": "synthetic",

                        "sku": f"SKU-{index}",

                        "model": model,

                        "forecast_origin":
                            date - pd.Timedelta(days=1),

                        "target_date": date,

                        "actual": 10.0,

                        "predicted": 10.0 - error,
                    }
                )

    predictions = pd.DataFrame(rows)

    metrics = (
        predictions.assign(
            mae=(
                predictions["actual"]
                - predictions["predicted"]
            ).abs()
        )
        .groupby(
            ["dataset", "sku", "model"],
            as_index=False,
        )["mae"]
        .mean()
    )

    metrics["mase_scale"] = 2.0

    metrics["mase"] = metrics["mae"] / 2.0

    return metrics, predictions


@pytest.fixture(scope="module")
def governance_results():

    return run_governance_experiment(
        build_threshold_environments(),
        batch_size=3,
    )


@pytest.fixture(scope="module")
def topology_results():

    return run_topology_experiment(
        build_threshold_environments().iloc[:2],
        batch_size=2,
    )


def test_forecasting_input_validation(
    matched_forecasts,
):

    metrics, predictions = matched_forecasts

    validate_forecast_inputs(
        metrics,
        predictions,
    )


def test_forecasting_validation_detects_wrong_mae(
    matched_forecasts,
):

    metrics, predictions = matched_forecasts

    metrics.loc[0, "mae"] += 1.0

    with pytest.raises(ValueError):

        validate_forecast_inputs(
            metrics,
            predictions,
        )


def test_forecasting_validation_detects_wrong_mase(
    matched_forecasts,
):

    metrics, predictions = matched_forecasts

    metrics.loc[0, "mase"] += 1.0

    with pytest.raises(ValueError):

        validate_forecast_inputs(
            metrics,
            predictions,
        )


def test_forecasting_comparison_count(
    forecasting_metrics,
):

    summary, series = (
        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
        )
    )

    assert len(summary) == 6

    assert len(series) == 18

    assert (
        summary["paired_series"] == 3
    ).all()


def test_forecasting_positive_difference_favours_rf(
    forecasting_metrics,
):

    summary, _ = (
        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
        )
    )

    row = summary[
        (summary["metric"] == "mae")
        & (summary["baseline_model"] == "NAIVE")
    ].iloc[0]

    assert row["mean_rf_advantage"] == 2.0

    assert row["rf_wins"] == 3

    assert row["baseline_wins"] == 0


def test_bootstrap_constant_paired_effect(
    forecasting_metrics,
):

    summary, _ = (
        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
        )
    )

    assert np.allclose(
        summary["bootstrap_lower_95"],
        summary["mean_rf_advantage"],
    )

    assert np.allclose(
        summary["bootstrap_upper_95"],
        summary["mean_rf_advantage"],
    )


def test_bootstrap_reproducibility(
    forecasting_metrics,
):

    first, _ = (
        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
            seed=42,
        )
    )

    second, _ = (
        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
            seed=42,
        )
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_incomplete_forecasting_pair_rejected(
    forecasting_metrics,
):

    incomplete = forecasting_metrics.iloc[:-1]

    with pytest.raises(ValueError):

        calculate_forecasting_effects(
            incomplete,
            replications=100,
        )


def test_undefined_forecasting_metric_rejected(
    forecasting_metrics,
):

    forecasting_metrics.loc[0, "mase"] = np.nan

    with pytest.raises(ValueError):

        calculate_forecasting_effects(
            forecasting_metrics,
            replications=100,
        )


def test_governance_violation_difference_all(
    governance_results,
):

    effects = calculate_governance_effects(
        governance_results
    )

    row = effects[
        (effects["scenario"] == "ALL")
        & (effects["scope"] == "ALL_ENVIRONMENTS")
        & (effects["metric"] == "governance_violation")
        & (effects["comparison"] == "DISABLED")
    ].iloc[0]

    assert row["matched_environments"] == 3

    assert row["comparison_events"] == 2

    assert row["reference_events"] == 0

    assert row["difference_pp"] == pytest.approx(
        200.0 / 3.0
    )


def test_governance_violation_difference_sensitive(
    governance_results,
):

    effects = calculate_governance_effects(
        governance_results
    )

    row = effects[
        (effects["scenario"] == "ALL")
        & (effects["scope"] == "APPROVAL_REQUIRED")
        & (effects["metric"] == "governance_violation")
        & (effects["comparison"] == "DISABLED")
    ].iloc[0]

    assert row["matched_environments"] == 2

    assert row["difference_pp"] == 100.0


def test_approval_rejection_release_effect(
    governance_results,
):

    effects = calculate_governance_effects(
        governance_results
    )

    row = effects[
        (effects["scenario"] == "ALL")
        & (effects["metric"] == "released")
        & (effects["comparison"] == "ENFORCED_APPROVE")
    ].iloc[0]

    assert row["difference_pp"] == 100.0


def test_topology_effect_count(topology_results):

    effects = calculate_topology_effects(
        topology_results
    )

    assert len(effects) == 275

    assert (
        effects["matched_environments"] == 2
    ).all()


def test_procurement_recovery_policy_effect(
    topology_results,
):

    effects = calculate_topology_effects(
        topology_results
    )

    rows = effects[
        (effects["failure_mode"] == "TRANSIENT")
        & (effects["failure_stage"] == "procurement")
        & (effects["metric"] == "agent_function_calls")
        & (effects["contrast_type"] == "RECOVERY_POLICY")
    ]

    assert len(rows) == 2

    assert (
        rows["mean_difference"] == 3.0
    ).all()

    assert (
        rows["min_difference"] == 3.0
    ).all()

    assert (
        rows["max_difference"] == 3.0
    ).all()


def test_architecture_function_call_effect_is_zero(
    topology_results,
):

    effects = calculate_topology_effects(
        topology_results
    )

    rows = effects[
        (effects["contrast_type"] == "ARCHITECTURE")
        & (effects["metric"] == "agent_function_calls")
    ]

    assert (
        rows["mean_difference"] == 0.0
    ).all()


def test_function_call_interaction_is_zero(
    topology_results,
):

    effects = calculate_topology_effects(
        topology_results
    )

    rows = effects[
        (effects["contrast_type"] == "INTERACTION")
        & (effects["metric"] == "agent_function_calls")
    ]

    assert (
        rows["mean_difference"] == 0.0
    ).all()


def test_operational_node_interaction(
    topology_results,
):

    effects = calculate_topology_effects(
        topology_results
    )

    row = effects[
        (effects["failure_mode"] == "TRANSIENT")
        & (effects["failure_stage"] == "procurement")
        & (
            effects["metric"]
            == "operational_node_invocations"
        )
        & (effects["contrast_type"] == "INTERACTION")
    ].iloc[0]

    assert row["mean_difference"] == 3.0


def test_governed_release_effect_is_zero(
    topology_results,
):

    effects = calculate_topology_effects(
        topology_results
    )

    rows = effects[
        effects["metric"] == "released"
    ]

    assert (
        rows["mean_difference"] == 0.0
    ).all()


def test_statistics_manifest(tmp_path):

    tables = {
        "example.csv": pd.DataFrame(
            {
                "effect": [1.0, 2.0],
            }
        ),
    }

    written = write_statistics(
        dataset_name="synthetic",

        tables=tables,

        source_metadata={"test": True},

        output_dir=tmp_path,
    )

    loaded = read_verified_bundle(
        tmp_path,
        "statistics_manifest.json",
        "synthetic",
    )

    assert written == loaded

    assert loaded["output_rows"]["example.csv"] == 2

    assert loaded["hypothesis_tests_performed"] is False


def test_corrupted_statistical_output_rejected(
    tmp_path,
):

    write_statistics(
        dataset_name="synthetic",

        tables={
            "example.csv": pd.DataFrame(
                {"effect": [1.0]}
            ),
        },

        source_metadata={"test": True},

        output_dir=tmp_path,
    )

    (
        tmp_path / "example.csv"
    ).write_text(
        "effect\n999.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        read_verified_bundle(
            tmp_path,
            "statistics_manifest.json",
            "synthetic",
        )