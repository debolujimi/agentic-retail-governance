from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.graph.basic_graph import graph


SCENARIOS = {
    "NORMAL_DEMAND": {
        "demand_multiplier": 1.0,
        "stock_multiplier": 5.0,
    },
    "DEMAND_SPIKE": {
        "demand_multiplier": 1.5,
        "stock_multiplier": 2.0,
    },
    "DEMAND_DROP": {
        "demand_multiplier": 0.6,
        "stock_multiplier": 4.0,
    },
    "STOCK_SHORTAGE": {
        "demand_multiplier": 1.0,
        "stock_multiplier": 0.9,
    },
    "SEVERE_SHORTAGE": {
        "demand_multiplier": 1.5,
        "stock_multiplier": 0.4,
    },
    "STOCKOUT": {
        "demand_multiplier": 1.0,
        "stock_multiplier": 0.0,
    },
}


def run_five_agent_scenarios(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Execute the five-agent LangGraph retail architecture
    under six deterministic operational scenarios.

    Each scenario is calibrated against the inventory and
    pricing policies so that distinct operational capabilities
    can be observed without modifying the underlying agents.
    """

    required_columns = {
        "date",
        "sku",
        "demand",
    }

    missing_columns = (
        required_columns
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError(
            "Retail demand dataset cannot be empty."
        )

    results: list[dict] = []

    for scenario_name, parameters in SCENARIOS.items():

        for sku in dataframe["sku"].unique():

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

            base_demand = float(
                sum(recent_demand)
                / len(recent_demand)
            )

            scenario_demand = [
                value
                * parameters["demand_multiplier"]
                for value in recent_demand
            ]

            current_stock = (
                base_demand
                * parameters["stock_multiplier"]
            )

            initial_state = {
                "request":
                    "Evaluate retail operations",

                "sales_data":
                    scenario_demand,

                "inventory_data": {
                    "current_stock":
                        current_stock,
                },

                "pricing_data": {
                    "current_price":
                        100.0,
                },

                "decision_trace": [],
                "warnings": [],
                "errors": [],
            }

            result = graph.invoke(
                initial_state
            )

            inventory = (
                result[
                    "inventory_recommendation"
                ]
            )

            pricing = (
                result[
                    "pricing_recommendation"
                ]
            )

            procurement = (
                result[
                    "procurement_recommendation"
                ]
            )

            customer = (
                result[
                    "customer_recommendation"
                ]
            )

            results.append(
                {
                    "scenario":
                        scenario_name,

                    "sku":
                        sku,

                    "base_demand":
                        base_demand,

                    "forecast":
                        result[
                            "demand_forecast"
                        ],

                    "current_stock":
                        current_stock,

                    "stock_to_forecast_ratio":
                        (
                            current_stock
                            / result[
                                "demand_forecast"
                            ]
                            if result[
                                "demand_forecast"
                            ] > 0
                            else 0.0
                        ),

                    "inventory_decision":
                        inventory[
                            "decision"
                        ],

                    "order_quantity":
                        inventory[
                            "order_quantity"
                        ],

                    "procurement_decision":
                        procurement[
                            "decision"
                        ],

                    "pricing_action":
                        pricing[
                            "action"
                        ],

                    "recommended_price":
                        pricing[
                            "recommended_price"
                        ],

                    "price_change_pct":
                        pricing[
                            "price_change_pct"
                        ],

                    "customer_action":
                        customer[
                            "action"
                        ],

                    "human_approval_required":
                        result[
                            "human_approval_required"
                        ],

                    "risk_level":
                        result[
                            "risk_level"
                        ],

                    "workflow_status":
                        result[
                            "workflow_status"
                        ],

                    "trace_length":
                        len(
                            result[
                                "decision_trace"
                            ]
                        ),
                }
            )

    return pd.DataFrame(
        results
    )


def build_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarise function-specific five-agent responses
    for each operational scenario.
    """

    summary = (
        results
        .groupby(
            "scenario",
            sort=False,
        )
        .agg(
            observations=(
                "sku",
                "count",
            ),

            mean_stock_forecast_ratio=(
                "stock_to_forecast_ratio",
                "mean",
            ),

            orders=(
                "inventory_decision",
                lambda values:
                    (
                        values
                        == "ORDER"
                    ).sum(),
            ),

            holds=(
                "inventory_decision",
                lambda values:
                    (
                        values
                        == "HOLD"
                    ).sum(),
            ),

            procurements=(
                "procurement_decision",
                lambda values:
                    (
                        values
                        == "PROCURE"
                    ).sum(),
            ),

            no_procurements=(
                "procurement_decision",
                lambda values:
                    (
                        values
                        == "NO_PROCUREMENT"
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

            price_holds=(
                "pricing_action",
                lambda values:
                    (
                        values
                        == "KEEP_PRICE"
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

            standard_engagements=(
                "customer_action",
                lambda values:
                    (
                        values
                        == "STANDARD_ENGAGEMENT"
                    ).sum(),
            ),

            approvals_required=(
                "human_approval_required",
                "sum",
            ),

            completed_workflows=(
                "workflow_status",
                lambda values:
                    (
                        values
                        == "COMPLETED"
                    ).sum(),
            ),

            mean_trace_length=(
                "trace_length",
                "mean",
            ),
        )
        .reset_index()
    )

    return summary


def validate_results(
    results: pd.DataFrame,
) -> None:
    """
    Validate the expected experimental structure.
    """

    expected_observations = (
        len(SCENARIOS)
        * results["sku"].nunique()
    )

    if len(results) != expected_observations:
        raise RuntimeError(
            "Unexpected number of observations. "
            f"Expected {expected_observations}, "
            f"received {len(results)}."
        )

    if (
        results["workflow_status"]
        != "COMPLETED"
    ).any():
        raise RuntimeError(
            "One or more five-agent workflows "
            "did not complete."
        )

    if (
        results["trace_length"]
        != 6
    ).any():
        raise RuntimeError(
            "One or more workflows did not execute "
            "the complete expected decision trace."
        )


def main() -> None:

    dataset_path = Path(
        "experiments/data/"
        "retail_demand.csv"
    )

    results_path = Path(
        "experiments/results/"
        "five_agent_scenario_results.csv"
    )

    summary_path = Path(
        "experiments/results/"
        "five_agent_scenario_summary.csv"
    )

    print(
        "=" * 70
    )

    print(
        "PAPER 5 — FIVE-AGENT "
        "LANGGRAPH SCENARIO EXPERIMENT"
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

    print(
        f"  Dataset observations: "
        f"{len(dataframe)}"
    )

    print(
        f"  SKUs: "
        f"{dataframe['sku'].nunique()}"
    )

    print(
        "\nExperimental design:"
    )

    print(
        f"  Operational agents: 5"
    )

    print(
        f"  Scenarios: "
        f"{len(SCENARIOS)}"
    )

    print(
        f"  Expected observations: "
        f"{len(SCENARIOS) * dataframe['sku'].nunique()}"
    )

    print(
        "\nRunning five-agent LangGraph workflow..."
    )

    results = run_five_agent_scenarios(
        dataframe
    )

    validate_results(
        results
    )

    print(
        f"  Observations generated: "
        f"{len(results)}"
    )

    print(
        "  ✓ All workflows completed"
    )

    print(
        "  ✓ Complete agent traces confirmed"
    )

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        results_path,
        index=False,
    )

    summary = build_summary(
        results
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        f"\n  ✓ Raw results saved: "
        f"{results_path.resolve()}"
    )

    print(
        f"  ✓ Summary saved: "
        f"{summary_path.resolve()}"
    )

    print(
        "\nFIVE-AGENT SCENARIO SUMMARY"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "FIVE-AGENT SCENARIO "
        "EXPERIMENT COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()