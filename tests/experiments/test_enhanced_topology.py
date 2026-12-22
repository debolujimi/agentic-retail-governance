from __future__ import annotations

import json

import pandas as pd
import pytest

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.runners.run_enhanced_governance import (
    build_threshold_environments,
)

from experiments.runners.run_enhanced_topology import (
    CONFIGURATIONS,
    FAILURE_CASES,
    OBSERVATIONS_PER_ENVIRONMENT,
    run_topology_experiment,
    validate_topology_results,
    summarise_topology,
    write_topology_results,
)

from src.graph.resilient_graph import (
    OPERATIONAL_STAGES,
)


@pytest.fixture(scope="module")
def environments():

    return (
        build_threshold_environments()
        .iloc[:2]
        .copy()
    )


@pytest.fixture(scope="module")
def results(environments):

    return run_topology_experiment(
        environments,
        batch_size=2,
    )


def test_factorial_design():

    assert len(CONFIGURATIONS) == 4

    assert len(FAILURE_CASES) == 11

    assert OBSERVATIONS_PER_ENVIRONMENT == 44


def test_expected_observation_count(results):

    assert len(results) == 88

    assert (
        results.groupby("environment_id").size()
        == 44
    ).all()


def test_no_duplicate_execution(results):

    assert not results.duplicated(
        [
            "environment_id",
            "architecture",
            "recovery_policy",
            "failure_mode",
            "failure_stage",
        ]
    ).any()


def test_matched_input_consistency(results):

    assert (
        results.groupby(
            "environment_id"
        )["input_sha256"].nunique()
        == 1
    ).all()


def test_equivalent_operational_recommendations(results):

    successful = results[
        results["released"]
    ]

    assert (
        successful.groupby(
            "environment_id"
        )["recommendation_sha256"].nunique()
        == 1
    ).all()


def test_no_failure_completes_correctly(results):

    rows = results[
        results["failure_mode"] == "NONE"
    ]

    assert len(rows) == 8

    assert rows["released"].all()

    assert (
        rows["stage_attempts"] == 5
    ).all()

    assert (
        rows["agent_function_calls"] == 5
    ).all()

    assert (
        rows["recomputed_successes"] == 0
    ).all()

    assert (
        rows["retry_attempts"] == 0
    ).all()

    assert (
        rows["recovery_status"] == "NOT_REQUIRED"
    ).all()


@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_transient_stage_local_recovery(
    results,
    stage,
):

    rows = results[
        (results["failure_mode"] == "TRANSIENT")
        & (results["failure_stage"] == stage)
        & (results["recovery_policy"] == "STAGE_LOCAL")
    ]

    assert len(rows) == 4

    assert rows["released"].all()

    assert (
        rows["stage_attempts"] == 6
    ).all()

    assert (
        rows["agent_function_calls"] == 5
    ).all()

    assert (
        rows["recomputed_successes"] == 0
    ).all()

    assert (
        rows["retry_attempts"] == 1
    ).all()


@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_transient_full_restart_recomputation(
    results,
    stage,
):

    stage_index = OPERATIONAL_STAGES.index(
        stage
    )

    rows = results[
        (results["failure_mode"] == "TRANSIENT")
        & (results["failure_stage"] == stage)
        & (results["recovery_policy"] == "FULL_RESTART")
    ]

    assert len(rows) == 4

    assert rows["released"].all()

    assert (
        rows["stage_attempts"] == 6 + stage_index
    ).all()

    assert (
        rows["agent_function_calls"] == 5 + stage_index
    ).all()

    assert (
        rows["recomputed_successes"] == stage_index
    ).all()

    assert (
        rows["restart_count"] == 1
    ).all()


def test_persistent_failures_terminate_safely(results):

    rows = results[
        results["failure_mode"] == "PERSISTENT"
    ]

    assert len(rows) == 40

    assert not rows["released"].any()

    assert not rows[
        "operational_completed"
    ].any()

    assert (
        rows["workflow_status"]
        == "FAILED_UNRECOVERED"
    ).all()

    assert (
        rows["recovery_status"] == "UNRECOVERED"
    ).all()

    assert (
        rows["failed_attempts"] == 2
    ).all()

    assert (
        rows["release_count"] == 0
    ).all()

    assert rows["approval_required"].isna().all()

    assert not rows[
        "approval_interrupt_observed"
    ].any()


def test_persistent_procurement_recomputation(results):

    rows = results[
        (results["failure_mode"] == "PERSISTENT")
        & (results["failure_stage"] == "procurement")
    ]

    local = rows[
        rows["recovery_policy"] == "STAGE_LOCAL"
    ]

    restart = rows[
        rows["recovery_policy"] == "FULL_RESTART"
    ]

    assert (
        local["agent_function_calls"] == 3
    ).all()

    assert (
        restart["agent_function_calls"] == 6
    ).all()

    assert (
        restart["recomputed_successes"] == 3
    ).all()


def test_architecture_node_invocations(results):

    separate_nodes = results[
        results["architecture"] == "FIVE_AGENT"
    ]

    composite_node = results[
        results["architecture"] == "SINGLE_AGENT"
    ]

    assert (
        separate_nodes["operational_node_invocations"]
        == separate_nodes["stage_attempts"]
    ).all()

    assert (
        composite_node["operational_node_invocations"]
        == (
            1
            + composite_node["failure_mode"]
            .ne("NONE")
            .astype(int)
        )
    ).all()


def test_recovery_policy_is_independent_of_topology(results):

    metrics = [
        "stage_attempts",
        "agent_function_calls",
        "recomputed_successes",
        "failed_attempts",
        "retry_attempts",
        "restart_count",
        "release_count",
    ]

    keys = [
        "environment_id",
        "recovery_policy",
        "failure_mode",
        "failure_stage",
    ]

    five = results[
        results["architecture"] == "FIVE_AGENT"
    ].set_index(keys).sort_index()

    single = results[
        results["architecture"] == "SINGLE_AGENT"
    ].set_index(keys).sort_index()

    pd.testing.assert_frame_equal(
        five[metrics],
        single[metrics],
    )


def test_sensitive_workflows_require_actual_approval(results):

    rows = results[
        (results["environment_id"] == "THRESHOLD_50")
        & results["released"]
    ]

    assert len(rows) == 24

    assert rows[
        "approval_interrupt_observed"
    ].all()

    assert rows["human_approved"].all()

    assert (
        rows["approval_status"] == "APPROVED"
    ).all()

    assert (
        rows["release_count"] == 1
    ).all()


def test_below_threshold_automatic_release(results):

    rows = results[
        (results["environment_id"] == "THRESHOLD_49")
        & results["released"]
    ]

    assert len(rows) == 24

    assert not rows[
        "approval_interrupt_observed"
    ].any()

    assert (
        rows["approval_status"] == "NOT_REQUIRED"
    ).all()


def test_no_governance_violations(results):

    assert not results[
        "governance_violation"
    ].any()


def test_summary_contains_all_factorial_cells(results):

    summary = summarise_topology(results)

    assert len(summary) == 44

    assert (
        summary["observations"] == 2
    ).all()


def test_recovery_rate_denominators(results):

    summary = summarise_topology(results)

    no_failure = summary[
        summary["failure_mode"] == "NONE"
    ]

    transient = summary[
        summary["failure_mode"] == "TRANSIENT"
    ]

    persistent = summary[
        summary["failure_mode"] == "PERSISTENT"
    ]

    assert no_failure[
        "recovery_rate_pct"
    ].isna().all()

    assert (
        transient["recovery_rate_pct"] == 100.0
    ).all()

    assert (
        persistent["recovery_rate_pct"] == 0.0
    ).all()


def test_scenario_summary(results):

    summary = summarise_topology(
        results,
        by_scenario=True,
    )

    assert len(summary) == 88


def test_validation_detects_corrupted_counters(
    results,
    environments,
):

    corrupted = results.copy()

    corrupted.loc[
        corrupted.index[0],
        "stage_attempts",
    ] += 1

    with pytest.raises(ValueError):

        validate_topology_results(
            corrupted,
            environments,
        )


def test_validation_detects_duplicate_execution(
    results,
    environments,
):

    corrupted = pd.concat(
        [
            results.iloc[:-1],
            results.iloc[:1],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        validate_topology_results(
            corrupted,
            environments,
        )


def test_validation_detects_different_inputs(
    results,
    environments,
):

    corrupted = results.copy()

    corrupted.loc[
        corrupted.index[0],
        "input_sha256",
    ] = "invalid"

    with pytest.raises(ValueError):

        validate_topology_results(
            corrupted,
            environments,
        )


def test_output_manifest_and_checksums(
    results,
    tmp_path,
):

    manifest = write_topology_results(
        results=results,
        dataset_name="threshold",
        source_metadata={"test": True},
        output_dir=tmp_path,
    )

    assert manifest["environments"] == 2

    assert manifest["configuration_count"] == 4

    assert manifest["failure_condition_count"] == 11

    assert manifest["result_observations"] == 88

    assert manifest["max_retries"] == 1

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        path = tmp_path / filename

        assert path.exists()

        assert calculate_sha256(path) == checksum

    saved_manifest = json.loads(
        (
            tmp_path / "topology_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_manifest == manifest


def test_empty_environments_rejected(environments):

    with pytest.raises(ValueError):

        run_topology_experiment(
            environments.iloc[:0]
        )


def test_invalid_batch_size_rejected(environments):

    with pytest.raises(ValueError):

        run_topology_experiment(
            environments,
            batch_size=0,
        )