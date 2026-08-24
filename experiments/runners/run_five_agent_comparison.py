from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.runners.run_five_agent_scenarios import (
    SCENARIOS,
)
from experiments.simulation.five_agent_comparison import (
    CONFIGURATIONS,
    execute_configuration,
)


REPLICATIONS = 100
RANDOM_SEED = 20260824


def _scenario_environment(
    *,
    recent_demand: list[float],
    demand_multiplier: float,
    stock_multiplier: float,
    random_multiplier: float,
) -> tuple[list[float], float]:
    """
    Construct one stochastic retail environment.

    The same random multiplier is reused across all architectural
    configurations for a given scenario/SKU/replication cell.
    This implements common-random-number matching.
    """

    if not recent_demand:
        raise ValueError(
            "recent_demand cannot be empty."
        )

    base_demand = float(
        sum(recent_demand)
        / len(recent_demand)
    )

    stochastic_demand = [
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
        stochastic_demand,
        current_stock,
    )


def run_comparison(
    dataframe: pd.DataFrame,
    *,
    replications: int = REPLICATIONS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Run matched stochastic comparisons of five operational-agent
    configurations.

    Experimental structure:
        configurations x scenarios x SKUs x replications

    All configurations within the same matched cell receive the
    identical stochastic demand environment.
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

    sku_values = (
        dataframe["sku"]
        .drop_duplicates()
        .tolist()
    )

    environment_id = 0

    for scenario_name, parameters in SCENARIOS.items():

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

        for sku in sku_values:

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

            for replication in range(
                1,
                replications + 1,
            ):

                environment_id += 1

                # -------------------------------------------------
                # Common random number
                #
                # A multiplicative demand perturbation introduces
                # controlled stochastic variation while preserving
                # the qualitative scenario condition.
                # -------------------------------------------------

                random_multiplier = float(
                    rng.lognormal(
                        mean=0.0,
                        sigma=0.08,
                    )
                )

                (
                    stochastic_demand,
                    current_stock,
                ) = _scenario_environment(
                    recent_demand=
                        recent_demand,
                    demand_multiplier=
                        demand_multiplier,
                    stock_multiplier=
                        stock_multiplier,
                    random_multiplier=
                        random_multiplier,
                )

                for configuration in CONFIGURATIONS:

                    result = execute_configuration(
                        configuration=
                            configuration,
                        scenario=
                            scenario_name,
                        demand=
                            stochastic_demand,
                        current_stock=
                            current_stock,
                        current_price=
                            100.0,
                    )

                    results.append(
                        {
                            "environment_id":
                                environment_id,

                            "replication":
                                replication,

                            "sku":
                                sku,

                            "random_multiplier":
                                random_multiplier,

                            **result,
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
    """
    Validate the common-random-number matched design.
    """

    configurations = len(
        CONFIGURATIONS
    )

    scenarios = len(
        SCENARIOS
    )

    skus = (
        results["sku"]
        .nunique()
    )

    expected_rows = (
        configurations
        * scenarios
        * skus
        * replications
    )

    if len(results) != expected_rows:
        raise RuntimeError(
            "Unexpected observation count. "
            f"Expected {expected_rows}, "
            f"received {len(results)}."
        )

    expected_environments = (
        scenarios
        * skus
        * replications
    )

    actual_environments = (
        results[
            "environment_id"
        ]
        .nunique()
    )

    if (
        actual_environments
        != expected_environments
    ):
        raise RuntimeError(
            "Unexpected number of matched environments."
        )

    counts = (
        results
        .groupby(
            "environment_id"
        )
        .size()
    )

    if not (
        counts == configurations
    ).all():
        raise RuntimeError(
            "Each matched environment must contain "
            "all configurations."
        )

    # All configurations must share the same random multiplier
    # within each matched environment.

    random_counts = (
        results
        .groupby(
            "environment_id"
        )[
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


def build_configuration_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce configuration-level comparison metrics.
    """

    summary = (
        results
        .groupby(
            "configuration",
            sort=False,
        )
        .agg(
            observations=(
                "environment_id",
                "count",
            ),

            active_agents=(
                "active_agents",
                "first",
            ),

            mean_capability_conformance=(
                "capability_conformance_rate",
                "mean",
            ),

            median_capability_conformance=(
                "capability_conformance_rate",
                "median",
            ),

            full_conformance_rate=(
                "capability_conformance_rate",
                lambda values:
                    (
                        values == 100.0
                    ).mean()
                    * 100.0,
            ),

            pricing_response_rate=(
                "pricing_action",
                lambda values:
                    (
                        values
                        != "DISABLED"
                    ).mean()
                    * 100.0,
            ),

            customer_response_rate=(
                "customer_action",
                lambda values:
                    (
                        values
                        != "DISABLED"
                    ).mean()
                    * 100.0,
            ),

            order_rate=(
                "inventory_decision",
                lambda values:
                    (
                        values == "ORDER"
                    ).mean()
                    * 100.0,
            ),

            procurement_rate=(
                "procurement_decision",
                lambda values:
                    (
                        values == "PROCURE"
                    ).mean()
                    * 100.0,
            ),

            approval_rate=(
                "human_approval_required",
                lambda values:
                    values.mean()
                    * 100.0,
            ),
        )
        .reset_index()
    )

    return summary


def build_scenario_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce configuration-by-scenario comparison metrics.
    """

    summary = (
        results
        .groupby(
            [
                "configuration",
                "scenario",
            ],
            sort=False,
        )
        .agg(
            observations=(
                "environment_id",
                "count",
            ),

            mean_capability_conformance=(
                "capability_conformance_rate",
                "mean",
            ),

            full_conformance_rate=(
                "capability_conformance_rate",
                lambda values:
                    (
                        values == 100.0
                    ).mean()
                    * 100.0,
            ),

            orders=(
                "inventory_decision",
                lambda values:
                    (
                        values == "ORDER"
                    ).sum(),
            ),

            price_increases=(
                "pricing_action",
                lambda values:
                    (
                        values
                        == "INCREASE_PRICE"
                    ).sum(),
            ),

            price_reductions=(
                "pricing_action",
                lambda values:
                    (
                        values
                        == "REDUCE_PRICE"
                    ).sum(),
            ),

            promotions=(
                "customer_action",
                lambda values:
                    (
                        values
                        == "PROMOTE_PRODUCT"
                    ).sum(),
            ),

            back_in_stock_alerts=(
                "customer_action",
                lambda values:
                    (
                        values
                        == "BACK_IN_STOCK_ALERT"
                    ).sum(),
            ),

            substitutes=(
                "customer_action",
                lambda values:
                    (
                        values
                        == "RECOMMEND_SUBSTITUTE"
                    ).sum(),
            ),
        )
        .reset_index()
    )

    return summary


def main() -> None:

    dataset_path = Path(
        "experiments/data/"
        "retail_demand.csv"
    )

    raw_path = Path(
        "experiments/results/"
        "five_agent_comparison_raw.csv"
    )

    configuration_path = Path(
        "experiments/results/"
        "five_agent_comparison_summary.csv"
    )

    scenario_path = Path(
        "experiments/results/"
        "five_agent_comparison_scenarios.csv"
    )

    print(
        "=" * 70
    )

    print(
        "PAPER 5 — MATCHED FIVE-AGENT "
        "COMPARISON EXPERIMENT"
    )

    print(
        "=" * 70
    )

    print(
        "\nLoading retail demand dataset..."
    )

    dataframe = pd.read_csv(
        dataset_path
    )

    sku_count = (
        dataframe["sku"]
        .nunique()
    )

    print(
        f"  Dataset observations: "
        f"{len(dataframe)}"
    )

    print(
        f"  SKUs: {sku_count}"
    )

    print(
        "\nExperimental design:"
    )

    print(
        f"  Configurations: "
        f"{len(CONFIGURATIONS)}"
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
        f"  Replications per scenario/SKU: "
        f"{REPLICATIONS}"
    )

    expected_observations = (
        len(CONFIGURATIONS)
        * len(SCENARIOS)
        * sku_count
        * REPLICATIONS
    )

    expected_environments = (
        len(SCENARIOS)
        * sku_count
        * REPLICATIONS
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
        "\nRunning matched comparison..."
    )

    results = run_comparison(
        dataframe,
        replications=
            REPLICATIONS,
        random_seed=
            RANDOM_SEED,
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
        replications=
            REPLICATIONS,
    )

    print(
        "  ✓ Matched structure valid"
    )

    print(
        "  ✓ Common-random-number pairing confirmed"
    )

    raw_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        raw_path,
        index=False,
    )

    configuration_summary = (
        build_configuration_summary(
            results
        )
    )

    configuration_summary.to_csv(
        configuration_path,
        index=False,
    )

    scenario_summary = (
        build_scenario_summary(
            results
        )
    )

    scenario_summary.to_csv(
        scenario_path,
        index=False,
    )

    print(
        f"\n  ✓ Raw results saved: "
        f"{raw_path.resolve()}"
    )

    print(
        f"  ✓ Configuration summary saved: "
        f"{configuration_path.resolve()}"
    )

    print(
        f"  ✓ Scenario summary saved: "
        f"{scenario_path.resolve()}"
    )

    print(
        "\nCONFIGURATION SUMMARY"
    )

    print(
        configuration_summary
        .round(2)
        .to_string(
            index=False
        )
    )

    print(
        "\nSCENARIO-SPECIFIC CAPABILITY CONFORMANCE"
    )

    display = (
        scenario_summary[
            [
                "configuration",
                "scenario",
                "observations",
                "mean_capability_conformance",
                "full_conformance_rate",
            ]
        ]
        .copy()
    )

    print(
        display
        .round(2)
        .to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MATCHED FIVE-AGENT COMPARISON COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()