from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.ablation.run_ablation import (
    CONFIGURATIONS,
    run_configuration,
)

from experiments.scenarios.scenario_definitions import (
    SCENARIOS,
)


@dataclass(frozen=True)
class StochasticSimulationConfig:
    """
    Configuration for repeated robustness simulations.

    The stochastic parameters represent controlled
    experimental perturbations. They are not empirical
    estimates of real-world probabilities.
    """

    replications: int = 100

    random_seed: int = 42

    # Relative standard deviation applied independently
    # to demand observations.
    demand_noise_std: float = 0.10

    # Relative standard deviation applied to the
    # scenario-specific stock level.
    stock_noise_std: float = 0.10

    # Scenario-specific probability of an operational
    # failure condition occurring during a replication.
    normal_failure_probability: float = 0.02

    demand_spike_failure_probability: float = 0.10

    demand_drop_failure_probability: float = 0.01

    stock_shortage_failure_probability: float = 0.20

    severe_shortage_failure_probability: float = 0.70

    def validate(self) -> None:
        """
        Validate simulation configuration.
        """

        if self.replications <= 0:
            raise ValueError(
                "replications must be positive."
            )

        if self.demand_noise_std < 0:
            raise ValueError(
                "demand_noise_std cannot be negative."
            )

        if self.stock_noise_std < 0:
            raise ValueError(
                "stock_noise_std cannot be negative."
            )

        probabilities = [
            self.normal_failure_probability,
            self.demand_spike_failure_probability,
            self.demand_drop_failure_probability,
            self.stock_shortage_failure_probability,
            self.severe_shortage_failure_probability,
        ]

        for probability in probabilities:

            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    "Failure probabilities must "
                    "be between 0 and 1."
                )

    def failure_probability(
        self,
        scenario: str,
    ) -> float:
        """
        Return the controlled failure probability for
        a scenario.
        """

        probabilities = {
            "NORMAL_DEMAND":
                self.normal_failure_probability,

            "DEMAND_SPIKE":
                self.demand_spike_failure_probability,

            "DEMAND_DROP":
                self.demand_drop_failure_probability,

            "STOCK_SHORTAGE":
                self.stock_shortage_failure_probability,

            "SEVERE_SHORTAGE":
                self.severe_shortage_failure_probability,
        }

        if scenario not in probabilities:
            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        return float(
            probabilities[scenario]
        )


def perturb_demand(
    demand: list[float],
    *,
    multiplier: float,
    noise_std: float,
    rng: np.random.Generator,
) -> list[float]:
    """
    Apply scenario scaling and multiplicative Gaussian
    perturbation to demand observations.

    Demand is truncated at zero.
    """

    if not demand:
        raise ValueError(
            "demand must contain at least one observation."
        )

    if multiplier < 0:
        raise ValueError(
            "multiplier cannot be negative."
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std cannot be negative."
        )

    base = np.asarray(
        demand,
        dtype=float,
    )

    if np.any(base < 0):
        raise ValueError(
            "demand observations cannot be negative."
        )

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=len(base),
    )

    perturbed = (
        base
        * multiplier
        * (1.0 + noise)
    )

    perturbed = np.clip(
        perturbed,
        a_min=0.0,
        a_max=None,
    )

    return (
        perturbed
        .astype(float)
        .tolist()
    )


def perturb_stock(
    base_stock: float,
    *,
    multiplier: float,
    noise_std: float,
    rng: np.random.Generator,
) -> float:
    """
    Apply scenario scaling and multiplicative
    perturbation to inventory.
    """

    if base_stock < 0:
        raise ValueError(
            "base_stock cannot be negative."
        )

    if multiplier < 0:
        raise ValueError(
            "multiplier cannot be negative."
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std cannot be negative."
        )

    noise = float(
        rng.normal(
            loc=0.0,
            scale=noise_std,
        )
    )

    perturbed = (
        base_stock
        * multiplier
        * (1.0 + noise)
    )

    return float(
        max(
            perturbed,
            0.0,
        )
    )


def sample_failure_condition(
    *,
    probability: float,
    rng: np.random.Generator,
) -> bool:
    """
    Sample whether an operational failure condition
    occurs during one simulation replication.
    """

    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            "probability must be between 0 and 1."
        )

    return bool(
        rng.random()
        < probability
    )


def simulate_replication(
    *,
    demand: list[float],
    base_stock: float,
    scenario_name: str,
    configuration: dict,
    replication: int,
    simulation_config: StochasticSimulationConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Execute one stochastic replication for one
    configuration × scenario × SKU combination.
    """

    if scenario_name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario_name}"
        )

    if replication <= 0:
        raise ValueError(
            "replication must be positive."
        )

    parameters = (
        SCENARIOS[
            scenario_name
        ]
    )

    stochastic_demand = perturb_demand(
        demand,
        multiplier=float(
            parameters[
                "demand_multiplier"
            ]
        ),
        noise_std=(
            simulation_config
            .demand_noise_std
        ),
        rng=rng,
    )

    stochastic_stock = perturb_stock(
        base_stock,
        multiplier=float(
            parameters[
                "stock_multiplier"
            ]
        ),
        noise_std=(
            simulation_config
            .stock_noise_std
        ),
        rng=rng,
    )

    probability = (
        simulation_config
        .failure_probability(
            scenario_name
        )
    )

    failure_condition = (
        sample_failure_condition(
            probability=probability,
            rng=rng,
        )
    )

    result = run_configuration(
        demand=stochastic_demand,
        current_stock=stochastic_stock,
        coordination=bool(
            configuration[
                "coordination"
            ]
        ),
        governance=bool(
            configuration[
                "governance"
            ]
        ),
        resilience=bool(
            configuration[
                "resilience"
            ]
        ),
        failure_condition=(
            failure_condition
        ),
    )

    return {
        "replication":
            replication,

        "failure_probability":
            probability,

        "stochastic_stock":
            stochastic_stock,

        **result,
    }


def run_stochastic_simulation(
    dataframe: pd.DataFrame,
    *,
    simulation_config: StochasticSimulationConfig
    | None = None,
) -> pd.DataFrame:
    """
    Execute the complete repeated stochastic
    robustness experiment.
    """

    config = (
        simulation_config
        or StochasticSimulationConfig()
    )

    config.validate()

    required_columns = {
        "sku",
        "date",
        "demand",
    }

    missing = (
        required_columns
        - set(
            dataframe.columns
        )
    )

    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    rng = np.random.default_rng(
        config.random_seed
    )

    results: list[dict] = []

    for scenario_name in SCENARIOS:
        for sku in dataframe["sku"].unique():
            sku_data = (
                dataframe[dataframe["sku"] == sku]
                .sort_values("date")
            )
            recent_demand = sku_data["demand"].tail(7).astype(float)

            if recent_demand.empty:
                continue

            demand = recent_demand.tolist()
            base_stock = float(recent_demand.mean()) * 2.0

            for replication in range(1, config.replications + 1):
                environment = generate_stochastic_environment(
                    demand=demand,
                    base_stock=base_stock,
                    scenario_name=scenario_name,
                    simulation_config=config,
                    rng=rng,
                )

                for configuration in CONFIGURATIONS:
                    result = execute_configuration_in_environment(
                        environment=environment,
                        configuration=configuration,
                        replication=replication,
                    )
                    results.append(
                        {
                            "configuration": configuration["name"],
                            "scenario": scenario_name,
                            "sku": sku,
                            **result,
                        }
                    )

    return pd.DataFrame(
        results
    )


def _small_dataset() -> pd.DataFrame:
    """Create the compact dataset used by the local regression test."""

    return pd.DataFrame(
        {
            "sku": ["SKU-1"] * 7,
            "date": pd.date_range("2024-01-01", periods=7),
            "demand": [10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 8.0],
        }
    )


def summarise_stochastic_results(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce configuration × scenario robustness
    summaries from stochastic simulation output.
    """

    if dataframe.empty:
        raise ValueError(
            "dataframe cannot be empty."
        )

    working = dataframe.copy()

    status = (
        working[
            "status"
        ]
        .astype(str)
        .str.upper()
    )

    working[
        "operational_completion"
    ] = (
        status.isin(
            [
                "SUCCESS",
                "RECOVERED",
            ]
        )
    )

    working[
        "failed_operation"
    ] = (
        status.eq(
            "FAILED"
        )
    )

    working[
        "coordinated_operation"
    ] = (
        working[
            "execution"
        ]
        .astype(str)
        .str.upper()
        .eq(
            "COORDINATED"
        )
    )

    grouped = (
    working
    .groupby(
        [
            "configuration",
            "scenario",
        ],
        sort=False,
    )
    .agg(
        observations=(
            "sku",
            "count",
        ),

        mean_forecast=(
            "forecast",
            "mean",
        ),

        mean_stock=(
            "stochastic_stock",
            "mean",
        ),

        mean_order_quantity=(
            "quantity",
            "mean",
        ),

        order_rate=(
            "order_required",
            "mean",
        ),

        failure_conditions=(
            "failure_condition",
            "sum",
        ),

        failure_incidence_rate=(
            "failure_condition",
            "mean",
        ),

        recovered_failures=(
            "recovered",
            "sum",
        ),

        operational_completion_rate=(
            "operational_completion",
            "mean",
        ),

        failure_rate=(
            "failed_operation",
            "mean",
        ),

        coordination_rate=(
            "coordinated_operation",
            "mean",
        ),

        governance_coverage_rate=(
            "governance_checked",
            "mean",
        ),

        governance_violation_rate=(
            "governance_violation",
            "mean",
        ),
    )
    .reset_index()
)

    grouped[
    "recovery_rate"
] = (
    grouped[
        "recovered_failures"
    ]
    .div(
        grouped[
            "failure_conditions"
        ]
        .replace(
            0,
            np.nan,
        )
    )
    * 100.0
)

    percentage_columns = [
    "order_rate",
    "failure_incidence_rate",
    "operational_completion_rate",
    "failure_rate",
    "coordination_rate",
    "governance_coverage_rate",
    "governance_violation_rate",
]

    for column in percentage_columns:

        grouped[column] = (
            grouped[column]
            * 100.0
        )

    return grouped

def generate_stochastic_environment(
    *,
    demand: list[float],
    base_stock: float,
    scenario_name: str,
    simulation_config: StochasticSimulationConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Generate one stochastic operating environment.

    The returned environment can be reused across all
    architectural configurations, creating a matched
    counterfactual experiment.
    """

    if scenario_name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario_name}"
        )

    parameters = (
        SCENARIOS[
            scenario_name
        ]
    )

    stochastic_demand = perturb_demand(
        demand,
        multiplier=float(
            parameters[
                "demand_multiplier"
            ]
        ),
        noise_std=(
            simulation_config
            .demand_noise_std
        ),
        rng=rng,
    )

    stochastic_stock = perturb_stock(
        base_stock,
        multiplier=float(
            parameters[
                "stock_multiplier"
            ]
        ),
        noise_std=(
            simulation_config
            .stock_noise_std
        ),
        rng=rng,
    )

    failure_probability = (
        simulation_config
        .failure_probability(
            scenario_name
        )
    )

    failure_condition = (
        sample_failure_condition(
            probability=(
                failure_probability
            ),
            rng=rng,
        )
    )

    return {
        "demand":
            stochastic_demand,

        "stock":
            stochastic_stock,

        "failure_probability":
            failure_probability,

        "failure_condition":
            failure_condition,
    }

def execute_configuration_in_environment(
    *,
    environment: dict,
    configuration: dict,
    replication: int,
) -> dict:
    """
    Execute one architectural configuration in a
    previously generated stochastic environment.
    """

    result = run_configuration(
        demand=environment[
            "demand"
        ],
        current_stock=environment[
            "stock"
        ],
        coordination=bool(
            configuration[
                "coordination"
            ]
        ),
        governance=bool(
            configuration[
                "governance"
            ]
        ),
        resilience=bool(
            configuration[
                "resilience"
            ]
        ),
        failure_condition=bool(
            environment[
                "failure_condition"
            ]
        ),
    )

    return {
        "replication":
            replication,

        "failure_probability":
            environment[
                "failure_probability"
            ],

        "stochastic_stock":
            environment[
                "stock"
            ],

        **result,
    }

def test_configurations_receive_identical_stochastic_environment():

    dataframe = _small_dataset()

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

    grouped = results.groupby(
        [
            "scenario",
            "sku",
            "replication",
        ]
    )

    for _, group in grouped:

        assert (
            group[
                "stochastic_stock"
            ]
            .nunique()
            == 1
        )

        assert (
            group[
                "failure_condition"
            ]
            .nunique()
            == 1
        )

        assert (
            group[
                "forecast"
            ]
            .nunique()
            == 1
        )