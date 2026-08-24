from __future__ import annotations

from pathlib import Path

import pandas as pd


# ===================================================================
# Project paths
# ===================================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
)

PUBLICATION_DIR = (
    RESULTS_DIR
    / "publication"
)


# ===================================================================
# Source files
# ===================================================================

FORECASTING_COMPARISON_PATH = (
    RESULTS_DIR
    / "forecasting_comparison.csv"
)

OPERATIONAL_METRICS_PATH = (
    RESULTS_DIR
    / "operational_metrics.csv"
)

ROBUSTNESS_SUMMARY_PATH = (
    RESULTS_DIR
    / "robustness_summary.csv"
)

ROBUSTNESS_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_paired_effects.csv"
)

ROBUSTNESS_SCENARIO_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_scenario_effects.csv"
)

FIVE_AGENT_COMPARISON_SUMMARY_PATH = (
    RESULTS_DIR
    / "five_agent_comparison_summary.csv"
)

FIVE_AGENT_COMPARISON_SCENARIOS_PATH = (
    RESULTS_DIR
    / "five_agent_comparison_scenarios.csv"
)

TOPOLOGY_RESILIENCE_SUMMARY_PATH = (
    RESULTS_DIR
    / "topology_resilience_summary.csv"
)


# ===================================================================
# Publication output files
# ===================================================================

TABLE1_PATH = (
    PUBLICATION_DIR
    / "table1_forecasting_performance.csv"
)

TABLE2_PATH = (
    PUBLICATION_DIR
    / "table2_operational_ablation.csv"
)

TABLE3_PATH = (
    PUBLICATION_DIR
    / "table3_robustness_by_scenario.csv"
)

TABLE4_PATH = (
    PUBLICATION_DIR
    / "table4_matched_architecture_effects.csv"
)

TABLE5_PATH = (
    PUBLICATION_DIR
    / "table5_five_agent_architecture_comparison.csv"
)

TABLE6_PATH = (
    PUBLICATION_DIR
    / "table6_topology_resilience.csv"
)

TABLES1_PATH = (
    PUBLICATION_DIR
    / "tableS1_resilience_scenario_effects.csv"
)

TABLES2_PATH = (
    PUBLICATION_DIR
    / "tableS2_five_agent_scenario_conformance.csv"
)


# ===================================================================
# Labels
# ===================================================================

CONFIGURATION_LABELS = {
    "FULL_SYSTEM":
        "Full system",

    "NO_COORDINATION":
        "No coordination",

    "NO_GOVERNANCE":
        "No governance",

    "NO_RESILIENCE":
        "No resilience",

    "SINGLE_AGENT":
        "Single agent",
}


FIVE_AGENT_CONFIGURATION_LABELS = {
    "FULL_FIVE_AGENT":
        "Full five-agent system",

    "NO_PRICING":
        "No pricing agent",

    "NO_CUSTOMER":
        "No customer agent",

    "THREE_AGENT_CORE":
        "Three-agent core",

    "SINGLE_AGENT":
        "Single-agent baseline",
}


SCENARIO_LABELS = {
    "NORMAL_DEMAND":
        "Normal demand",

    "DEMAND_SPIKE":
        "Demand spike",

    "DEMAND_DROP":
        "Demand drop",

    "STOCK_SHORTAGE":
        "Stock shortage",

    "SEVERE_SHORTAGE":
        "Severe shortage",

    "STOCKOUT":
        "Stockout",
}


TOPOLOGY_LABELS = {
    "THREE_AGENT_CORE":
        "Three-agent MAS",

    "SINGLE_AGENT":
        "Single-agent",
}


FAILURE_LABELS = {
    "NONE":
        "None",

    "DEMAND":
        "Demand",

    "INVENTORY":
        "Inventory",

    "PROCUREMENT":
        "Procurement",
}


# ===================================================================
# Helpers
# ===================================================================

def require_file(
    path: Path,
) -> None:
    """
    Fail clearly if an expected experimental result
    file is unavailable.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def save_table(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:
    """
    Save a publication table as CSV.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        path,
        index=False,
    )


# ===================================================================
# Table 1
# ===================================================================

def generate_forecasting_table() -> pd.DataFrame:
    """
    Table 1 — Aggregate forecasting performance
    across SKUs for each forecasting model.
    """

    require_file(
        FORECASTING_COMPARISON_PATH
    )

    dataframe = pd.read_csv(
        FORECASTING_COMPARISON_PATH
    )

    column_map = {
        "model": "Model",
        "Model": "Model",

        "mae": "MAE",
        "MAE": "MAE",

        "rmse": "RMSE",
        "RMSE": "RMSE",

        "mape": "MAPE",
        "MAPE": "MAPE",
    }

    dataframe = dataframe.rename(
        columns=column_map
    )

    required = [
        "Model",
        "MAE",
        "RMSE",
        "MAPE",
    ]

    missing = [
        column
        for column in required
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            "Forecasting comparison file is missing "
            f"columns: {missing}"
        )

    # ---------------------------------------------------------
    # Aggregate SKU-level forecasting metrics by model.
    # ---------------------------------------------------------

    output = (
        dataframe
        .groupby(
            "Model",
            as_index=False,
        )
        .agg(
            MAE=(
                "MAE",
                "mean",
            ),
            RMSE=(
                "RMSE",
                "mean",
            ),
            MAPE=(
                "MAPE",
                "mean",
            ),
        )
    )

    output[
        "MAE"
    ] = output[
        "MAE"
    ].round(2)

    output[
        "RMSE"
    ] = output[
        "RMSE"
    ].round(2)

    output[
        "MAPE"
    ] = output[
        "MAPE"
    ].round(2)

    model_labels = {
        "SEASONAL_NAIVE":
            "Seasonal naive",

        "RANDOM_FOREST":
            "Random forest",

        "MOVING_AVERAGE":
            "Moving average",

        "NAIVE":
            "Naive",
    }

    output[
        "Model"
    ] = (
        output[
            "Model"
        ]
        .map(
            model_labels
        )
        .fillna(
            output[
                "Model"
            ]
        )
    )

    output = (
        output
        .sort_values(
            "MAE"
        )
        .reset_index(
            drop=True
        )
    )

    return output

# ===================================================================
# Table 2
# ===================================================================

def generate_operational_ablation_table() -> pd.DataFrame:
    """
    Table 2 — Deterministic operational ablation.
    """

    require_file(
        OPERATIONAL_METRICS_PATH
    )

    dataframe = pd.read_csv(
        OPERATIONAL_METRICS_PATH
    )

    order = [
        "FULL_SYSTEM",
        "NO_COORDINATION",
        "NO_GOVERNANCE",
        "NO_RESILIENCE",
        "SINGLE_AGENT",
    ]

    dataframe[
        "configuration"
    ] = pd.Categorical(
        dataframe[
            "configuration"
        ],
        categories=order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            "configuration"
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Configuration":
                dataframe[
                    "configuration"
                ]
                .astype(str)
                .map(
                    CONFIGURATION_LABELS
                ),

            "N":
                dataframe[
                    "observations"
                ]
                .astype(int),

            "Nominal success (%)":
                dataframe[
                    "nominal_success_rate"
                ]
                .round(1),

            "Operational completion (%)":
                dataframe[
                    "operational_completion_rate"
                ]
                .round(1),

            "Failure (%)":
                dataframe[
                    "failure_rate"
                ]
                .round(1),

            "Order decision (%)":
                dataframe[
                    "order_decision_rate"
                ]
                .round(1),

            "Coordination (%)":
                dataframe[
                    "coordination_rate"
                ]
                .round(1),

            "Governance compliance (%)":
                dataframe[
                    "governance_compliance_rate"
                ]
                .round(1),

            "Recovery (%)":
                dataframe[
                    "recovery_rate"
                ]
                .round(1),
        }
    )

    return output


# ===================================================================
# Table 3
# ===================================================================

def generate_robustness_scenario_table() -> pd.DataFrame:
    """
    Table 3 — Stochastic robustness by scenario.
    """

    require_file(
        ROBUSTNESS_SUMMARY_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SUMMARY_PATH
    )

    configuration_order = [
        "FULL_SYSTEM",
        "NO_COORDINATION",
        "NO_GOVERNANCE",
        "NO_RESILIENCE",
        "SINGLE_AGENT",
    ]

    scenario_order = [
        "NORMAL_DEMAND",
        "DEMAND_SPIKE",
        "DEMAND_DROP",
        "STOCK_SHORTAGE",
        "SEVERE_SHORTAGE",
    ]

    dataframe[
        "configuration"
    ] = pd.Categorical(
        dataframe[
            "configuration"
        ],
        categories=configuration_order,
        ordered=True,
    )

    dataframe[
        "scenario"
    ] = pd.Categorical(
        dataframe[
            "scenario"
        ],
        categories=scenario_order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            [
                "configuration",
                "scenario",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Configuration":
                dataframe[
                    "configuration"
                ]
                .astype(str)
                .map(
                    CONFIGURATION_LABELS
                ),

            "Scenario":
                dataframe[
                    "scenario"
                ]
                .astype(str)
                .map(
                    SCENARIO_LABELS
                ),

            "N":
                dataframe[
                    "observations"
                ]
                .astype(int),

            "Completion (%)":
                dataframe[
                    "operational_completion_rate"
                ]
                .round(1),

            "Failure (%)":
                dataframe[
                    "failure_rate"
                ]
                .round(1),

            "Gov. violation (%)":
                dataframe[
                    "governance_violation_rate"
                ]
                .round(1),

            "Recovery (%)":
                dataframe[
                    "recovery_rate"
                ]
                .round(1),
        }
    )

    return output


# ===================================================================
# Table 4
# ===================================================================

def generate_matched_effects_table() -> pd.DataFrame:
    """
    Table 4 — Selected matched architecture effects.
    """

    require_file(
        ROBUSTNESS_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_EFFECTS_PATH
    )

    selected = [
        (
            "NO_COORDINATION",
            "coordination",
        ),
        (
            "NO_GOVERNANCE",
            "governance_compliance",
        ),
        (
            "NO_GOVERNANCE",
            "governance_violation",
        ),
        (
            "NO_RESILIENCE",
            "operational_completion",
        ),
        (
            "NO_RESILIENCE",
            "unrecovered_failure",
        ),
        (
            "NO_RESILIENCE",
            "recovery",
        ),
        (
            "SINGLE_AGENT",
            "operational_completion",
        ),
        (
            "SINGLE_AGENT",
            "coordination",
        ),
        (
            "SINGLE_AGENT",
            "governance_compliance",
        ),
        (
            "SINGLE_AGENT",
            "governance_violation",
        ),
        (
            "SINGLE_AGENT",
            "recovery",
        ),
    ]

    outcome_labels = {
        "coordination":
            "Coordination",

        "governance_compliance":
            "Governance compliance",

        "governance_violation":
            "Governance violation",

        "operational_completion":
            "Operational completion",

        "unrecovered_failure":
            "Unrecovered failure",

        "recovery":
            "Recovery",
    }

    rows: list[dict] = []

    for (
        configuration,
        metric,
    ) in selected:

        match = dataframe[
            (
                dataframe[
                    "configuration"
                ]
                == configuration
            )
            &
            (
                dataframe[
                    "metric"
                ]
                == metric
            )
        ]

        if match.empty:
            continue

        row = match.iloc[0]

        rows.append(
            {
                "Configuration":
                    CONFIGURATION_LABELS[
                        configuration
                    ],

                "Outcome":
                    outcome_labels[
                        metric
                    ],

                "Matched pairs":
                    int(
                        row[
                            "n_pairs"
                        ]
                    ),

                "Full system (%)":
                    round(
                        float(
                            row[
                                "full_system_rate"
                            ]
                        ),
                        2,
                    ),

                "Ablated system (%)":
                    round(
                        float(
                            row[
                                "ablated_rate"
                            ]
                        ),
                        2,
                    ),

                "Architecture advantage (pp)":
                    round(
                        float(
                            row[
                                "architecture_advantage_pp"
                            ]
                        ),
                        2,
                    ),

                "95% CI":
                    (
                        "["
                        f"{float(row['ci_lower_pp']):.2f}, "
                        f"{float(row['ci_upper_pp']):.2f}"
                        "]"
                    ),

                "Affected pairs":
                    int(
                        row[
                            "affected_pairs"
                        ]
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ===================================================================
# Supplementary Table S1
# ===================================================================

def generate_resilience_supplementary_table() -> pd.DataFrame:
    """
    Supplementary Table S1 — Resilience effects
    by scenario.
    """

    require_file(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    dataframe = dataframe[
        (
            dataframe[
                "configuration"
            ]
            == "NO_RESILIENCE"
        )
        &
        (
            dataframe[
                "metric"
            ]
            == "operational_completion"
        )
    ].copy()

    scenario_order = [
        "DEMAND_DROP",
        "NORMAL_DEMAND",
        "DEMAND_SPIKE",
        "STOCK_SHORTAGE",
        "SEVERE_SHORTAGE",
    ]

    dataframe[
        "scenario"
    ] = pd.Categorical(
        dataframe[
            "scenario"
        ],
        categories=scenario_order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            "scenario"
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Scenario":
                dataframe[
                    "scenario"
                ]
                .astype(str)
                .map(
                    SCENARIO_LABELS
                ),

            "Matched pairs":
                dataframe[
                    "n_pairs"
                ]
                .astype(int),

            "Full system (%)":
                dataframe[
                    "full_system_rate"
                ]
                .round(1),

            "No resilience (%)":
                dataframe[
                    "ablated_rate"
                ]
                .round(1),

            "Resilience advantage (pp)":
                dataframe[
                    "architecture_advantage_pp"
                ]
                .round(1),

            "95% CI":
                dataframe.apply(
                    lambda row:
                    (
                        "["
                        f"{float(row['ci_lower_pp']):.2f}, "
                        f"{float(row['ci_upper_pp']):.2f}"
                        "]"
                    ),
                    axis=1,
                ),

            "Affected pairs":
                dataframe[
                    "affected_pairs"
                ]
                .astype(int),
        }
    )

    return output


# ===================================================================
# Table 5
# ===================================================================

def generate_five_agent_architecture_table() -> pd.DataFrame:
    """
    Table 5 — Five-agent architecture comparison.
    """

    require_file(
        FIVE_AGENT_COMPARISON_SUMMARY_PATH
    )

    dataframe = pd.read_csv(
        FIVE_AGENT_COMPARISON_SUMMARY_PATH
    )

    order = [
        "FULL_FIVE_AGENT",
        "NO_PRICING",
        "NO_CUSTOMER",
        "THREE_AGENT_CORE",
        "SINGLE_AGENT",
    ]

    dataframe[
        "configuration"
    ] = pd.Categorical(
        dataframe[
            "configuration"
        ],
        categories=order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            "configuration"
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Configuration":
                dataframe[
                    "configuration"
                ]
                .astype(str)
                .map(
                    FIVE_AGENT_CONFIGURATION_LABELS
                ),

            "N":
                dataframe[
                    "observations"
                ]
                .astype(int),

            "Active agents":
                dataframe[
                    "active_agents"
                ]
                .astype(int),

            "Mean capability conformance (%)":
                dataframe[
                    "mean_capability_conformance"
                ]
                .round(2),

            "Median capability conformance (%)":
                dataframe[
                    "median_capability_conformance"
                ]
                .round(2),

            "Full conformance (%)":
                dataframe[
                    "full_conformance_rate"
                ]
                .round(2),

            "Pricing response (%)":
                dataframe[
                    "pricing_response_rate"
                ]
                .round(2),

            "Customer response (%)":
                dataframe[
                    "customer_response_rate"
                ]
                .round(2),

            "Order rate (%)":
                dataframe[
                    "order_rate"
                ]
                .round(2),

            "Approval rate (%)":
                dataframe[
                    "approval_rate"
                ]
                .round(2),
        }
    )

    return output


# ===================================================================
# Table 6
# ===================================================================

def generate_topology_resilience_table() -> pd.DataFrame:
    """
    Table 6 — Multi-agent versus single-agent
    topology resilience.
    """

    require_file(
        TOPOLOGY_RESILIENCE_SUMMARY_PATH
    )

    dataframe = pd.read_csv(
        TOPOLOGY_RESILIENCE_SUMMARY_PATH
    )

    topology_order = [
        "THREE_AGENT_CORE",
        "SINGLE_AGENT",
    ]

    failure_order = [
        "NONE",
        "DEMAND",
        "INVENTORY",
        "PROCUREMENT",
    ]

    dataframe[
        "topology"
    ] = pd.Categorical(
        dataframe[
            "topology"
        ],
        categories=topology_order,
        ordered=True,
    )

    dataframe[
        "failure_stage"
    ] = pd.Categorical(
        dataframe[
            "failure_stage"
        ],
        categories=failure_order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            [
                "failure_stage",
                "topology",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Topology":
                dataframe[
                    "topology"
                ]
                .astype(str)
                .map(
                    TOPOLOGY_LABELS
                ),

            "Failure stage":
                dataframe[
                    "failure_stage"
                ]
                .astype(str)
                .map(
                    FAILURE_LABELS
                ),

            "N":
                dataframe[
                    "observations"
                ]
                .astype(int),

            "Completion (%)":
                dataframe[
                    "completion_rate"
                ]
                .round(1),

            "Recovery (%)":
                dataframe[
                    "recovery_rate"
                ]
                .round(1),

            "Mean stage executions":
                dataframe[
                    "mean_stage_executions"
                ]
                .round(1),

            "Repeated executions":
                dataframe[
                    "mean_repeated_stage_executions"
                ]
                .round(1),

            "Restart scope":
                dataframe[
                    "mean_restart_scope"
                ]
                .round(1),

            "Recovery attempts":
                dataframe[
                    "mean_recovery_attempts"
                ]
                .round(1),
        }
    )

    return output


# ===================================================================
# Supplementary Table S2
# ===================================================================

def generate_five_agent_supplementary_table() -> pd.DataFrame:
    """
    Supplementary Table S2 — Scenario-specific
    five-agent capability conformance.
    """

    require_file(
        FIVE_AGENT_COMPARISON_SCENARIOS_PATH
    )

    dataframe = pd.read_csv(
        FIVE_AGENT_COMPARISON_SCENARIOS_PATH
    )

    configuration_order = [
        "FULL_FIVE_AGENT",
        "NO_PRICING",
        "NO_CUSTOMER",
        "THREE_AGENT_CORE",
        "SINGLE_AGENT",
    ]

    scenario_order = [
        "NORMAL_DEMAND",
        "DEMAND_SPIKE",
        "DEMAND_DROP",
        "STOCK_SHORTAGE",
        "SEVERE_SHORTAGE",
        "STOCKOUT",
    ]

    dataframe[
        "configuration"
    ] = pd.Categorical(
        dataframe[
            "configuration"
        ],
        categories=configuration_order,
        ordered=True,
    )

    dataframe[
        "scenario"
    ] = pd.Categorical(
        dataframe[
            "scenario"
        ],
        categories=scenario_order,
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            [
                "configuration",
                "scenario",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    output = pd.DataFrame(
        {
            "Configuration":
                dataframe[
                    "configuration"
                ]
                .astype(str)
                .map(
                    FIVE_AGENT_CONFIGURATION_LABELS
                ),

            "Scenario":
                dataframe[
                    "scenario"
                ]
                .astype(str)
                .map(
                    SCENARIO_LABELS
                ),

            "N":
                dataframe[
                    "observations"
                ]
                .astype(int),

            "Mean capability conformance (%)":
                dataframe[
                    "mean_capability_conformance"
                ]
                .round(2),

            "Full conformance (%)":
                dataframe[
                    "full_conformance_rate"
                ]
                .round(2),

            "Orders":
                dataframe[
                    "orders"
                ]
                .astype(int),

            "Price increases":
                dataframe[
                    "price_increases"
                ]
                .astype(int),

            "Price reductions":
                dataframe[
                    "price_reductions"
                ]
                .astype(int),

            "Promotions":
                dataframe[
                    "promotions"
                ]
                .astype(int),

            "Back-in-stock alerts":
                dataframe[
                    "back_in_stock_alerts"
                ]
                .astype(int),

            "Substitutes":
                dataframe[
                    "substitutes"
                ]
                .astype(int),
        }
    )

    return output


# ===================================================================
# Main
# ===================================================================

def main() -> None:

    print("=" * 70)

    print(
        "PAPER 5 — PUBLICATION TABLE GENERATOR"
    )

    print("=" * 70)

    PUBLICATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nGenerating Table 1..."
    )

    table1 = (
        generate_forecasting_table()
    )

    save_table(
        table1,
        TABLE1_PATH,
    )

    print(
        f"  ✓ {TABLE1_PATH.name}"
    )

    print(
        "\nGenerating Table 2..."
    )

    table2 = (
        generate_operational_ablation_table()
    )

    save_table(
        table2,
        TABLE2_PATH,
    )

    print(
        f"  ✓ {TABLE2_PATH.name}"
    )

    print(
        "\nGenerating Table 3..."
    )

    table3 = (
        generate_robustness_scenario_table()
    )

    save_table(
        table3,
        TABLE3_PATH,
    )

    print(
        f"  ✓ {TABLE3_PATH.name}"
    )

    print(
        "\nGenerating Table 4..."
    )

    table4 = (
        generate_matched_effects_table()
    )

    save_table(
        table4,
        TABLE4_PATH,
    )

    print(
        f"  ✓ {TABLE4_PATH.name}"
    )

    print(
        "\nGenerating Table 5..."
    )

    table5 = (
        generate_five_agent_architecture_table()
    )

    save_table(
        table5,
        TABLE5_PATH,
    )

    print(
        f"  ✓ {TABLE5_PATH.name}"
    )

    print(
        "\nGenerating Table 6..."
    )

    table6 = (
        generate_topology_resilience_table()
    )

    save_table(
        table6,
        TABLE6_PATH,
    )

    print(
        f"  ✓ {TABLE6_PATH.name}"
    )

    print(
        "\nGenerating Supplementary Table S1..."
    )

    table_s1 = (
        generate_resilience_supplementary_table()
    )

    save_table(
        table_s1,
        TABLES1_PATH,
    )

    print(
        f"  ✓ {TABLES1_PATH.name}"
    )

    print(
        "\nGenerating Supplementary Table S2..."
    )

    table_s2 = (
        generate_five_agent_supplementary_table()
    )

    save_table(
        table_s2,
        TABLES2_PATH,
    )

    print(
        f"  ✓ {TABLES2_PATH.name}"
    )

    print(
        "\nTABLE 1 — FORECASTING PERFORMANCE"
    )

    print(
        table1.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 2 — OPERATIONAL ABLATION"
    )

    print(
        table2.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 4 — MATCHED ARCHITECTURE EFFECTS"
    )

    print(
        table4.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 5 — FIVE-AGENT ARCHITECTURE COMPARISON"
    )

    print(
        table5.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 6 — TOPOLOGY RESILIENCE"
    )

    print(
        table6.to_string(
            index=False
        )
    )

    print(
        "\nSUPPLEMENTARY TABLE S1 — RESILIENCE EFFECT"
    )

    print(
        table_s1.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PUBLICATION TABLE GENERATION COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()