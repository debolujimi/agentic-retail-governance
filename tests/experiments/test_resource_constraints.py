import pandas as pd
import pytest

from experiments.resource_constraints.run_resource_constraints import (
    RESOURCE_LEVELS,
    RESOURCE_MULTIPLIERS,
    run_resource_constraint_experiment,
    simulate_execution,
    summarise_results,
)


def test_simulate_execution_returns_expected_structure():

    result = simulate_execution(
        workload=1,
        resource_level="HIGH",
    )

    assert result["resource_level"] == "HIGH"
    assert result["workload"] == 1
    assert result["latency_seconds"] > 0


def test_simulate_execution_rejects_invalid_resource_level():

    with pytest.raises(ValueError):

        simulate_execution(
            workload=1,
            resource_level="INVALID",
        )


def test_simulate_execution_rejects_invalid_workload():

    with pytest.raises(ValueError):

        simulate_execution(
            workload=0,
            resource_level="HIGH",
        )


def test_all_resource_levels_are_defined():

    assert set(RESOURCE_LEVELS) == {
        "LOW",
        "MEDIUM",
        "HIGH",
    }


def test_resource_multipliers_have_expected_order():

    assert (
        RESOURCE_MULTIPLIERS["LOW"]
        > RESOURCE_MULTIPLIERS["MEDIUM"]
        > RESOURCE_MULTIPLIERS["HIGH"]
    )


def test_replicated_experiment_has_expected_number_of_rows():

    results = run_resource_constraint_experiment(
        workload=1,
        repetitions=2,
    )

    assert len(results) == 6


def test_replicated_experiment_contains_all_resource_levels():

    results = run_resource_constraint_experiment(
        workload=1,
        repetitions=2,
    )

    assert set(
        results["resource_level"]
    ) == {
        "LOW",
        "MEDIUM",
        "HIGH",
    }


def test_each_resource_level_has_expected_repetitions():

    results = run_resource_constraint_experiment(
        workload=1,
        repetitions=3,
    )

    counts = (
        results["resource_level"]
        .value_counts()
        .to_dict()
    )

    assert counts == {
        "LOW": 3,
        "MEDIUM": 3,
        "HIGH": 3,
    }


def test_run_ids_are_repeated_for_each_condition():

    results = run_resource_constraint_experiment(
        workload=1,
        repetitions=3,
    )

    for resource_level in RESOURCE_LEVELS:

        run_ids = (
            results[
                results["resource_level"]
                == resource_level
            ]["run_id"]
            .tolist()
        )

        assert run_ids == [1, 2, 3]


def test_summary_contains_expected_statistics():

    results = pd.DataFrame(
        {
            "resource_level": [
                "LOW",
                "LOW",
                "HIGH",
                "HIGH",
            ],
            "workload": [
                100,
                100,
                100,
                100,
            ],
            "latency_seconds": [
                1.0,
                3.0,
                0.5,
                1.5,
            ],
        }
    )

    summary = summarise_results(
        results
    )

    assert set(
        summary["resource_level"]
    ) == {
        "LOW",
        "HIGH",
    }

    low = summary[
        summary["resource_level"] == "LOW"
    ].iloc[0]

    assert low["n"] == 2
    assert low["mean_latency"] == pytest.approx(2.0)
    assert low["median_latency"] == pytest.approx(2.0)
    assert low["min_latency"] == pytest.approx(1.0)
    assert low["max_latency"] == pytest.approx(3.0)


def test_summary_requires_required_columns():

    invalid_results = pd.DataFrame(
        {
            "resource_level": ["LOW"],
        }
    )

    with pytest.raises(ValueError):

        summarise_results(
            invalid_results
        )