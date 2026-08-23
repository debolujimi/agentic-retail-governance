from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.ablation.run_ablation import (
    CONFIGURATIONS,
)

from experiments.scenarios.scenario_definitions import (
    SCENARIOS,
)

from experiments.simulation.stochastic_simulation import (
    StochasticSimulationConfig,
    perturb_demand,
    perturb_stock,
    run_stochastic_simulation,
    sample_failure_condition,
    simulate_replication,
    summarise_stochastic_results,
)


def _small_dataset() -> pd.DataFrame:

    records = []

    for day in range(
        1,
        8,
    ):

        records.append(
            {
                "sku": "SKU-001",
                "date": (
                    f"2026-01-{day:02d}"
                ),
                "demand": (
                    20.0
                    + day
                ),
            }
        )

    return pd.DataFrame(
        records
    )


def test_simulation_configuration_validates():

    config = (
        StochasticSimulationConfig(
            replications=10
        )
    )

    config.validate()


def test_simulation_rejects_invalid_replications():

    config = (
        StochasticSimulationConfig(
            replications=0
        )
    )

    with pytest.raises(
        ValueError
    ):
        config.validate()


def test_simulation_rejects_invalid_probability():

    config = (
        StochasticSimulationConfig(
            severe_shortage_failure_probability=1.5
        )
    )

    with pytest.raises(
        ValueError
    ):
        config.validate()


def test_perturb_demand_is_reproducible():

    first_rng = (
        np.random.default_rng(
            42
        )
    )

    second_rng = (
        np.random.default_rng(
            42
        )
    )

    first = perturb_demand(
        [10.0, 20.0, 30.0],
        multiplier=1.5,
        noise_std=0.10,
        rng=first_rng,
    )

    second = perturb_demand(
        [10.0, 20.0, 30.0],
        multiplier=1.5,
        noise_std=0.10,
        rng=second_rng,
    )

    assert first == second


def test_perturbed_demand_cannot_be_negative():

    rng = np.random.default_rng(
        42
    )

    result = perturb_demand(
        [1.0, 2.0, 3.0],
        multiplier=1.0,
        noise_std=10.0,
        rng=rng,
    )

    assert all(
        value >= 0.0
        for value in result
    )


def test_perturbed_stock_cannot_be_negative():

    rng = np.random.default_rng(
        42
    )

    result = perturb_stock(
        10.0,
        multiplier=1.0,
        noise_std=10.0,
        rng=rng,
    )

    assert result >= 0.0


def test_failure_probability_zero_never_fails():

    rng = np.random.default_rng(
        42
    )

    outcomes = [
        sample_failure_condition(
            probability=0.0,
            rng=rng,
        )
        for _ in range(100)
    ]

    assert not any(outcomes)


def test_failure_probability_one_always_fails():

    rng = np.random.default_rng(
        42
    )

    outcomes = [
        sample_failure_condition(
            probability=1.0,
            rng=rng,
        )
        for _ in range(100)
    ]

    assert all(outcomes)


def test_single_replication_preserves_configuration():

    config = (
        StochasticSimulationConfig(
            replications=1,
            demand_noise_std=0.0,
            stock_noise_std=0.0,
            severe_shortage_failure_probability=1.0,
        )
    )

    rng = np.random.default_rng(
        42
    )

    full_system = (
        CONFIGURATIONS[0]
    )

    result = simulate_replication(
        demand=[
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
        ],
        base_stock=40.0,
        scenario_name=(
            "SEVERE_SHORTAGE"
        ),
        configuration=(
            full_system
        ),
        replication=1,
        simulation_config=config,
        rng=rng,
    )

    assert (
        result[
            "failure_condition"
        ]
        is True
    )

    assert (
        result["status"]
        == "RECOVERED"
    )

    assert (
        result["recovered"]
        is True
    )

    assert (
        result["execution"]
        == "COORDINATED"
    )


def test_stochastic_simulation_has_expected_size():

    dataframe = (
        _small_dataset()
    )

    config = (
        StochasticSimulationConfig(
            replications=2,
            random_seed=42,
        )
    )

    results = (
        run_stochastic_simulation(
            dataframe,
            simulation_config=config,
        )
    )

    expected = (
        len(CONFIGURATIONS)
        * len(SCENARIOS)
        * 1
        * 2
    )

    assert len(results) == expected


def test_stochastic_simulation_is_reproducible():

    dataframe = (
        _small_dataset()
    )

    config = (
        StochasticSimulationConfig(
            replications=2,
            random_seed=42,
        )
    )

    first = (
        run_stochastic_simulation(
            dataframe,
            simulation_config=config,
        )
    )

    second = (
        run_stochastic_simulation(
            dataframe,
            simulation_config=config,
        )
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_summary_contains_all_configuration_scenario_cells():

    dataframe = (
        _small_dataset()
    )

    config = (
        StochasticSimulationConfig(
            replications=2,
            random_seed=42,
        )
    )

    results = (
        run_stochastic_simulation(
            dataframe,
            simulation_config=config,
        )
    )

    summary = (
        summarise_stochastic_results(
            results
        )
    )

    expected_cells = (
        len(CONFIGURATIONS)
        * len(SCENARIOS)
    )

    assert len(summary) == expected_cells


def test_no_resilience_can_fail_when_failure_occurs():

    config = (
        StochasticSimulationConfig(
            replications=1,
            demand_noise_std=0.0,
            stock_noise_std=0.0,
            severe_shortage_failure_probability=1.0,
        )
    )

    rng = np.random.default_rng(
        42
    )

    no_resilience = next(
        configuration
        for configuration in CONFIGURATIONS
        if configuration[
            "name"
        ]
        == "NO_RESILIENCE"
    )

    result = simulate_replication(
        demand=[
            20.0
        ] * 7,
        base_stock=40.0,
        scenario_name=(
            "SEVERE_SHORTAGE"
        ),
        configuration=(
            no_resilience
        ),
        replication=1,
        simulation_config=config,
        rng=rng,
    )

    assert (
        result[
            "failure_condition"
        ]
        is True
    )

    assert (
        result["status"]
        == "FAILED"
    )

    assert (
        result["recovered"]
        is False
    )

def test_recovery_rate_is_conditional_on_failure_conditions():

    dataframe = pd.DataFrame(
        [
            {
                "configuration": "FULL_SYSTEM",
                "scenario": "SEVERE_SHORTAGE",
                "sku": "SKU-001",
                "forecast": 100.0,
                "stochastic_stock": 40.0,
                "quantity": 70.0,
                "order_required": True,
                "failure_condition": True,
                "status": "RECOVERED",
                "recovered": True,
                "execution": "COORDINATED",
                "governance_checked": True,
                "governance_violation": False,
            },
            {
                "configuration": "FULL_SYSTEM",
                "scenario": "SEVERE_SHORTAGE",
                "sku": "SKU-002",
                "forecast": 100.0,
                "stochastic_stock": 50.0,
                "quantity": 60.0,
                "order_required": True,
                "failure_condition": False,
                "status": "SUCCESS",
                "recovered": False,
                "execution": "COORDINATED",
                "governance_checked": True,
                "governance_violation": False,
            },
        ]
    )

    summary = summarise_stochastic_results(
        dataframe
    )

    row = summary.iloc[0]

    assert row["failure_conditions"] == 1
    assert row["recovered_failures"] == 1
    assert row["failure_incidence_rate"] == 50.0
    assert row["recovery_rate"] == 100.0