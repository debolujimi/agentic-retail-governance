from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.scenarios.scenario_definitions import (
    SCENARIOS,
)


GOVERNANCE_THRESHOLD = 50.0


CONFIGURATIONS = [
    {
        "name": "FULL_SYSTEM",
        "coordination": True,
        "governance": True,
        "resilience": True,
    },
    {
        "name": "NO_COORDINATION",
        "coordination": False,
        "governance": True,
        "resilience": True,
    },
    {
        "name": "NO_GOVERNANCE",
        "coordination": True,
        "governance": False,
        "resilience": True,
    },
    {
        "name": "NO_RESILIENCE",
        "coordination": True,
        "governance": True,
        "resilience": False,
    },
    {
        "name": "SINGLE_AGENT",
        "coordination": False,
        "governance": False,
        "resilience": False,
    },
]


def run_configuration(
    demand: list[float],
    current_stock: float,
    coordination: bool,
    governance: bool,
    resilience: bool,
    failure_condition: bool = False,
    governance_threshold: float = GOVERNANCE_THRESHOLD,
) -> dict:
    """
    Execute one ablation configuration under a fixed workload.

    The inventory decision is held constant across configurations.

    Ablated components affect their respective operational mechanisms:

    - coordination -> coordinated versus direct execution
    - governance -> governance evaluation and approval control
    - resilience -> recovery from simulated operational failure
    """

    if not demand:
        raise ValueError(
            "demand must contain at least one observation."
        )

    if current_stock < 0:
        raise ValueError(
            "current_stock cannot be negative."
        )

    if governance_threshold < 0:
        raise ValueError(
            "governance_threshold cannot be negative."
        )

    # ---------------------------------------------------------
    # Demand / inventory decision
    # ---------------------------------------------------------

    forecast = (
        sum(demand)
        / len(demand)
    )

    reorder_point = (
        forecast
        + 10.0
    )

    order_required = (
        current_stock
        < reorder_point
    )

    quantity = (
        max(
            reorder_point
            - current_stock,
            0.0,
        )
        if order_required
        else 0.0
    )

    # ---------------------------------------------------------
    # Governance evaluation
    # ---------------------------------------------------------

    # A decision may objectively require governance even
    # when the governance component has been ablated.
    governance_required = (
        quantity
        >= governance_threshold
    )

    governance_enabled = (
        governance
    )

    if governance_enabled:

        # Governance evaluates the decision.
        governance_checked = True

        approval_required = (
            governance_required
        )

        if approval_required:

            approval = (
                "HUMAN_APPROVAL_REQUIRED"
            )

        else:

            approval = (
                "AUTO_APPROVED"
            )

        governance_violation = False

    else:

        # Governance has been deliberately removed.
        governance_checked = False

        approval_required = False

        if governance_required:

            approval = (
                "GOVERNANCE_BYPASSED"
            )

            governance_violation = True

        else:

            approval = (
                "UNGOVERNED_EXECUTION"
            )

            governance_violation = False

    # ---------------------------------------------------------
    # Coordination
    # ---------------------------------------------------------

    if coordination:

        execution = (
            "COORDINATED"
        )

    else:

        execution = (
            "DIRECT"
        )

    # ---------------------------------------------------------
    # Resilience
    # ---------------------------------------------------------

    if failure_condition:

        if resilience:

            status = (
                "RECOVERED"
            )

            recovered = True

        else:

            status = (
                "FAILED"
            )

            recovered = False

    else:

        status = (
            "SUCCESS"
        )

        recovered = False

    # ---------------------------------------------------------
    # Result
    # ---------------------------------------------------------

    return {
        "forecast":
            forecast,

        "reorder_point":
            reorder_point,

        "order_required":
            order_required,

        "quantity":
            quantity,

        # Governance
        "governance_enabled":
            governance_enabled,

        "governance_required":
            governance_required,

        "governance_checked":
            governance_checked,

        "governance_violation":
            governance_violation,

        "approval_required":
            approval_required,

        "approval":
            approval,

        # Coordination
        "execution":
            execution,

        # Resilience
        "failure_condition":
            failure_condition,

        "status":
            status,

        "recovered":
            recovered,
    }


def main() -> None:
    """
    Execute the complete ablation experiment across:

    - five system configurations;
    - five operational scenarios; and
    - all SKUs in the retail dataset.
    """

    dataframe = pd.read_csv(
        "experiments/data/retail_demand.csv"
    )

    results: list[dict] = []

    for configuration in CONFIGURATIONS:

        for (
            scenario_name,
            parameters,
        ) in SCENARIOS.items():

            for sku in (
                dataframe["sku"]
                .unique()
            ):

                sku_data = (
                    dataframe[
                        dataframe["sku"]
                        == sku
                    ]
                    .sort_values(
                        "date"
                    )
                )

                recent_demand = (
                    sku_data["demand"]
                    .tail(7)
                )

                base_demand = float(
                    recent_demand.mean()
                )

                demand = (
                    recent_demand
                    .astype(float)
                    .tolist()
                )

                scenario_demand = [
                    float(value)
                    * float(
                        parameters[
                            "demand_multiplier"
                        ]
                    )
                    for value in demand
                ]

                current_stock = (
                    base_demand
                    * 2.0
                    * float(
                        parameters[
                            "stock_multiplier"
                        ]
                    )
                )

                # Severe shortage represents the
                # controlled operational failure condition.
                failure_condition = (
                    scenario_name
                    == "SEVERE_SHORTAGE"
                )

                result = (
                    run_configuration(
                        demand=scenario_demand,
                        current_stock=current_stock,
                        coordination=configuration[
                            "coordination"
                        ],
                        governance=configuration[
                            "governance"
                        ],
                        resilience=configuration[
                            "resilience"
                        ],
                        failure_condition=(
                            failure_condition
                        ),
                    )
                )

                results.append(
                    {
                        "configuration":
                            configuration[
                                "name"
                            ],

                        "scenario":
                            scenario_name,

                        "sku":
                            sku,

                        **result,
                    }
                )

    results_dataframe = (
        pd.DataFrame(
            results
        )
    )

    output_path = Path(
        "experiments/results/"
        "ablation_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dataframe.to_csv(
        output_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    summary = (
        results_dataframe
        .groupby(
            "configuration"
        )
        .agg(
            observations=(
                "sku",
                "count",
            ),
            mean_quantity=(
                "quantity",
                "mean",
            ),
            orders_required=(
                "order_required",
                "sum",
            ),
            governance_required=(
                "governance_required",
                "sum",
            ),
            governance_checks=(
                "governance_checked",
                "sum",
            ),
            governance_violations=(
                "governance_violation",
                "sum",
            ),
            human_approvals=(
                "approval_required",
                "sum",
            ),
            coordinated_executions=(
                "execution",
                lambda values:
                    (
                        values
                        == "COORDINATED"
                    ).sum(),
            ),
            successful_runs=(
                "status",
                lambda values:
                    (
                        values
                        == "SUCCESS"
                    ).sum(),
            ),
            recovered_runs=(
                "recovered",
                "sum",
            ),
            failed_runs=(
                "status",
                lambda values:
                    (
                        values
                        == "FAILED"
                    ).sum(),
            ),
        )
        .reset_index()
    )

    print(
        "\nABLATION EXPERIMENT SUMMARY"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        f"\nResults saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()