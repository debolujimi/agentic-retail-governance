from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.runners.run_five_agent_scenarios import (
    SCENARIOS,
)
from experiments.simulation.topology_resilience import (
    FailureStage,
    Topology,
    run_topology,
)


REPLICATIONS = 100
RANDOM_SEED = 20260824

TOPOLOGIES = [
    Topology.THREE_AGENT_CORE,
    Topology.SINGLE_AGENT,
]

FAILURE_STAGES = [
    FailureStage.NONE,
    FailureStage.DEMAND,
    FailureStage.INVENTORY,
    FailureStage.PROCUREMENT,
]


def _build_environment(
    *,
    recent_demand: list[float],
    demand_multiplier: float,
    stock_multiplier: float,
    random_multiplier: float,
) -> tuple[list[float], float]:

    if not recent_demand:
        raise ValueError(
            "recent_demand cannot be empty."
        )

    base_demand = float(
        sum(recent_demand)
        / len(recent_demand)
    )

    demand = [
        max(
            value
            * demand_multiplier
            * random_multiplier,
            0.0,
        )
        for value in recent_demand
    ]

    current_stock = (
        base_demand
        * stock_multiplier
    )

    return (
        demand,
        current_stock,
    )


def run_experiment(
    dataframe: pd.DataFrame,
    *,
    replications: int = REPLICATIONS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Run a matched topology-resilience experiment.

    Experimental structure:
        2 topologies
        x 6 scenarios
        x 10 SKUs
        x 4 failure stages
        x 100 replications

    All topologies within each matched environment receive:
        - the same stochastic demand draw,
        - the same stock level,
        - the same failure location,
        - the same operational policy.
    """

    if replications <= 0:
        raise ValueError(
            "replications must be greater than zero."
        )

    required_columns = {
        "date",
        "sku",
        "demand",
    }

    missing = (
        required_columns
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing)}"
        )

    if dataframe.empty:
        raise ValueError(
            "Retail demand dataset cannot be empty."
        )

    rng = np.random.default_rng(
        random_seed
    )

    results: list[dict] = []

    environment_id = 0

    skus = (
        dataframe["sku"]
        .drop_duplicates()
        .tolist()
    )

    for scenario_name, parameters in SCENARIOS.items():

        demand_multiplier = float(
            parameters["demand_multiplier"]
        )

        stock_multiplier = float(
            parameters["stock_multiplier"]
        )

        for sku in skus:

            sku_data = (
                dataframe[
                    dataframe["sku"] == sku
                ]
                .sort_values("date")
            )

            recent_demand = (
                sku_data["demand"]
                .tail(7)
                .astype(float)
                .tolist()
            )

            if not recent_demand:
                raise ValueError(
                    f"No demand observations available for {sku}."
                )

            for failure_stage in FAILURE_STAGES:

                for replication in range(
                    1,
                    replications + 1,
                ):

                    environment_id += 1

                    random_multiplier = float(
                        rng.lognormal(
                            mean=0.0,
                            sigma=0.08,
                        )
                    )

                    (
                        demand,
                        current_stock,
                    ) = _build_environment(
                        recent_demand=
                            recent_demand,
                        demand_multiplier=
                            demand_multiplier,
                        stock_multiplier=
                            stock_multiplier,
                        random_multiplier=
                            random_multiplier,
                    )

                    for topology in TOPOLOGIES:

                        result = run_topology(
                            topology=topology,
                            demand=demand,
                            current_stock=current_stock,
                            failure_stage=failure_stage,
                            recovery_enabled=True,
                        )

                        results.append(
                            {
                                "environment_id":
                                    environment_id,

                                "replication":
                                    replication,

                                "scenario":
                                    scenario_name,

                                "sku":
                                    sku,

                                "failure_stage":
                                    failure_stage.value,

                                "random_multiplier":
                                    random_multiplier,

                                "topology":
                                    result.topology,

                                "completed":
                                    result.completed,

                                "recovered":
                                    result.recovered,

                                "forecast":
                                    result.forecast,

                                "inventory_decision":
                                    result.inventory_decision,

                                "order_quantity":
                                    result.order_quantity,

                                "procurement_decision":
                                    result.procurement_decision,

                                "stage_executions":
                                    result.stage_executions,

                                "repeated_stage_executions":
                                    result.repeated_stage_executions,

                                "restart_scope":
                                    result.restart_scope,

                                "failure_events":
                                    result.failure_events,

                                "recovery_attempts":
                                    result.recovery_attempts,
                            }
                        )

    return pd.DataFrame(
        results
    )


def validate_matched_structure(
    results: pd.DataFrame,
    *,
    replications: int,
) -> None:

    expected_rows = (
        len(TOPOLOGIES)
        * len(SCENARIOS)
        * results["sku"].nunique()
        * len(FAILURE_STAGES)
        * replications
    )

    if len(results) != expected_rows:
        raise RuntimeError(
            "Unexpected observation count. "
            f"Expected {expected_rows}, "
            f"received {len(results)}."
        )

    expected_environments = (
        len(SCENARIOS)
        * results["sku"].nunique()
        * len(FAILURE_STAGES)
        * replications
    )

    if (
        results["environment_id"].nunique()
        != expected_environments
    ):
        raise RuntimeError(
            "Unexpected number of matched environments."
        )

    topology_counts = (
        results
        .groupby("environment_id")
        .size()
    )

    if not (
        topology_counts
        == len(TOPOLOGIES)
    ).all():
        raise RuntimeError(
            "Each matched environment must contain "
            "both topology configurations."
        )

    random_counts = (
        results
        .groupby("environment_id")[
            "random_multiplier"
        ]
        .nunique()
    )

    if not (
        random_counts == 1
    ).all():
        raise RuntimeError(
            "Common-random-number pairing failed."
        )

    failure_counts = (
        results
        .groupby("environment_id")[
            "failure_stage"
        ]
        .nunique()
    )

    if not (
        failure_counts == 1
    ).all():
        raise RuntimeError(
            "Failure-stage pairing failed."
        )


def build_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:

    return (
        results
        .groupby(
            [
                "topology",
                "failure_stage",
            ],
            sort=False,
        )
        .agg(
            observations=(
                "environment_id",
                "count",
            ),

            completion_rate=(
                "completed",
                lambda values:
                    values.mean()
                    * 100.0,
            ),

            recovery_rate=(
                "recovered",
                lambda values:
                    values.mean()
                    * 100.0,
            ),

            mean_stage_executions=(
                "stage_executions",
                "mean",
            ),

            mean_repeated_stage_executions=(
                "repeated_stage_executions",
                "mean",
            ),

            mean_restart_scope=(
                "restart_scope",
                "mean",
            ),

            mean_recovery_attempts=(
                "recovery_attempts",
                "mean",
            ),
        )
        .reset_index()
    )


def build_matched_effects(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare THREE_AGENT_CORE directly with SINGLE_AGENT
    within identical matched environments.
    """

    mas = (
        results[
            results["topology"]
            == Topology.THREE_AGENT_CORE.value
        ]
        .copy()
    )

    single = (
        results[
            results["topology"]
            == Topology.SINGLE_AGENT.value
        ]
        .copy()
    )

    merged = mas.merge(
        single,
        on=[
            "environment_id",
            "replication",
            "scenario",
            "sku",
            "failure_stage",
        ],
        suffixes=(
            "_mas",
            "_single",
        ),
        validate="one_to_one",
    )

    merged[
        "stage_execution_saving"
    ] = (
        merged[
            "stage_executions_single"
        ]
        - merged[
            "stage_executions_mas"
        ]
    )

    merged[
        "restart_scope_reduction"
    ] = (
        merged[
            "restart_scope_single"
        ]
        - merged[
            "restart_scope_mas"
        ]
    )

    merged[
        "repeated_execution_saving"
    ] = (
        merged[
            "repeated_stage_executions_single"
        ]
        - merged[
            "repeated_stage_executions_mas"
        ]
    )

    return merged


def build_effect_summary(
    matched: pd.DataFrame,
) -> pd.DataFrame:

    return (
        matched
        .groupby(
            "failure_stage",
            sort=False,
        )
        .agg(
            matched_pairs=(
                "environment_id",
                "count",
            ),

            mean_stage_execution_saving=(
                "stage_execution_saving",
                "mean",
            ),

            median_stage_execution_saving=(
                "stage_execution_saving",
                "median",
            ),

            mean_restart_scope_reduction=(
                "restart_scope_reduction",
                "mean",
            ),

            mean_repeated_execution_saving=(
                "repeated_execution_saving",
                "mean",
            ),

            mas_advantage_rate=(
                "stage_execution_saving",
                lambda values:
                    (
                        values > 0
                    ).mean()
                    * 100.0,
            ),
        )
        .reset_index()
    )


def main() -> None:

    dataset_path = Path(
        "experiments/data/"
        "retail_demand.csv"
    )

    raw_path = Path(
        "experiments/results/"
        "topology_resilience_raw.csv"
    )

    summary_path = Path(
        "experiments/results/"
        "topology_resilience_summary.csv"
    )

    matched_path = Path(
        "experiments/results/"
        "topology_resilience_matched.csv"
    )

    effects_path = Path(
        "experiments/results/"
        "topology_resilience_effects.csv"
    )

    print(
        "=" * 70
    )

    print(
        "PAPER 5 — MATCHED TOPOLOGY "
        "RESILIENCE EXPERIMENT"
    )

    print(
        "=" * 70
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    sku_count = (
        dataframe["sku"]
        .nunique()
    )

    expected_environments = (
        len(SCENARIOS)
        * sku_count
        * len(FAILURE_STAGES)
        * REPLICATIONS
    )

    expected_observations = (
        expected_environments
        * len(TOPOLOGIES)
    )

    print(
        "\nExperimental design:"
    )

    print(
        f"  Topologies: "
        f"{len(TOPOLOGIES)}"
    )

    print(
        f"  Scenarios: "
        f"{len(SCENARIOS)}"
    )

    print(
        f"  SKUs: "
        f"{sku_count}"
    )

    print(
        f"  Failure stages: "
        f"{len(FAILURE_STAGES)}"
    )

    print(
        f"  Replications: "
        f"{REPLICATIONS}"
    )

    print(
        f"  Matched environments: "
        f"{expected_environments}"
    )

    print(
        f"  Expected observations: "
        f"{expected_observations}"
    )

    print(
        "\nRunning topology experiment..."
    )

    results = run_experiment(
        dataframe,
        replications=REPLICATIONS,
        random_seed=RANDOM_SEED,
    )

    print(
        f"  Observations generated: "
        f"{len(results)}"
    )

    print(
        "\nValidating matched structure..."
    )

    validate_matched_structure(
        results,
        replications=REPLICATIONS,
    )

    print(
        "  ✓ Matched structure valid"
    )

    print(
        "  ✓ Common-random-number pairing confirmed"
    )

    summary = build_summary(
        results
    )

    matched = build_matched_effects(
        results
    )

    effects = build_effect_summary(
        matched
    )

    raw_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        raw_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    matched.to_csv(
        matched_path,
        index=False,
    )

    effects.to_csv(
        effects_path,
        index=False,
    )

    print(
        "\nTOPOLOGY SUMMARY"
    )

    print(
        summary
        .round(3)
        .to_string(
            index=False
        )
    )

    print(
        "\nMATCHED TOPOLOGY EFFECTS"
    )

    print(
        effects
        .round(3)
        .to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MATCHED TOPOLOGY RESILIENCE "
        "EXPERIMENT COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()