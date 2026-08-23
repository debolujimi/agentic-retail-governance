from __future__ import annotations

from pathlib import Path

import pandas as pd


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


# -------------------------------------------------------------------
# Source files
# -------------------------------------------------------------------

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


# -------------------------------------------------------------------
# Publication outputs
# -------------------------------------------------------------------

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

TABLES1_PATH = (
    PUBLICATION_DIR
    / "tableS1_resilience_scenario_effects.csv"
)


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
}


MODEL_LABELS = {
    "NAIVE":
        "Naive",

    "MOVING_AVERAGE":
        "Moving average",

    "SEASONAL_NAIVE":
        "Seasonal naive",

    "RANDOM_FOREST":
        "Random forest",
}


METRIC_LABELS = {
    "operational_completion":
        "Operational completion",

    "unrecovered_failure":
        "Unrecovered failure",

    "coordination":
        "Coordination",

    "governance_coverage":
        "Governance coverage",

    "governance_compliance":
        "Governance compliance",

    "governance_violation":
        "Governance violation",

    "recovery":
        "Recovery",
}


def require_file(
    path: Path,
) -> None:
    """
    Fail clearly when an expected source result
    file is missing.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Required result file not found: "
            f"{path}"
        )


def round_columns(
    dataframe: pd.DataFrame,
    columns: list[str],
    digits: int = 2,
) -> pd.DataFrame:
    """
    Round selected numeric columns when present.
    """

    dataframe = dataframe.copy()

    for column in columns:

        if column in dataframe.columns:

            dataframe[column] = (
                dataframe[column]
                .round(digits)
            )

    return dataframe


def format_ci(
    lower: float,
    upper: float,
) -> str:
    """
    Format a confidence interval for publication.
    """

    if (
        pd.isna(lower)
        or pd.isna(upper)
    ):
        return ""

    return (
        f"[{lower:.2f}, {upper:.2f}]"
    )


def generate_forecasting_table() -> pd.DataFrame:
    """
    Table 1:
    Overall forecasting performance by model.
    """

    require_file(
        FORECASTING_COMPARISON_PATH
    )

    dataframe = pd.read_csv(
        FORECASTING_COMPARISON_PATH
    )

    required_columns = {
        "model",
        "mae",
        "rmse",
        "mape",
    }

    missing = (
        required_columns
        - set(
            dataframe.columns
        )
    )

    if missing:
        raise ValueError(
            "Forecasting comparison file is "
            "missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    table = (
        dataframe
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            MAE=(
                "mae",
                "mean",
            ),
            RMSE=(
                "rmse",
                "mean",
            ),
            MAPE=(
                "mape",
                "mean",
            ),
        )
    )

    table[
        "Model"
    ] = (
        table[
            "model"
        ]
        .map(
            MODEL_LABELS
        )
        .fillna(
            table[
                "model"
            ]
        )
    )

    table = table[
        [
            "Model",
            "MAE",
            "RMSE",
            "MAPE",
        ]
    ]

    table = round_columns(
        table,
        [
            "MAE",
            "RMSE",
            "MAPE",
        ],
    )

    table = (
        table
        .sort_values(
            "MAE"
        )
        .reset_index(
            drop=True
        )
    )

    return table


def generate_operational_ablation_table() -> pd.DataFrame:
    """
    Table 2:
    Configuration-level operational ablation results.
    """

    require_file(
        OPERATIONAL_METRICS_PATH
    )

    dataframe = pd.read_csv(
        OPERATIONAL_METRICS_PATH
    )

    required_columns = {
        "configuration",
        "observations",
        "nominal_success_rate",
        "operational_completion_rate",
        "failure_rate",
        "order_decision_rate",
        "coordination_rate",
        "governance_compliance_rate",
        "recovery_rate",
    }

    missing = (
        required_columns
        - set(
            dataframe.columns
        )
    )

    if missing:
        raise ValueError(
            "Operational metrics file is "
            "missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    table = dataframe[
        [
            "configuration",
            "observations",
            "nominal_success_rate",
            "operational_completion_rate",
            "failure_rate",
            "order_decision_rate",
            "coordination_rate",
            "governance_compliance_rate",
            "recovery_rate",
        ]
    ].copy()

    table[
        "Configuration"
    ] = (
        table[
            "configuration"
        ]
        .map(
            CONFIGURATION_LABELS
        )
        .fillna(
            table[
                "configuration"
            ]
        )
    )

    table = table.rename(
        columns={
            "observations":
                "N",

            "nominal_success_rate":
                "Nominal success (%)",

            "operational_completion_rate":
                "Operational completion (%)",

            "failure_rate":
                "Failure (%)",

            "order_decision_rate":
                "Order decision (%)",

            "coordination_rate":
                "Coordination (%)",

            "governance_compliance_rate":
                "Governance compliance (%)",

            "recovery_rate":
                "Recovery (%)",
        }
    )

    table = table[
        [
            "Configuration",
            "N",
            "Nominal success (%)",
            "Operational completion (%)",
            "Failure (%)",
            "Order decision (%)",
            "Coordination (%)",
            "Governance compliance (%)",
            "Recovery (%)",
        ]
    ]

    table = round_columns(
        table,
        [
            "Nominal success (%)",
            "Operational completion (%)",
            "Failure (%)",
            "Order decision (%)",
            "Coordination (%)",
            "Governance compliance (%)",
            "Recovery (%)",
        ],
    )

    return table


def generate_robustness_scenario_table() -> pd.DataFrame:
    """
    Table 3:
    Stochastic robustness results by scenario
    and architecture.
    """

    require_file(
        ROBUSTNESS_SUMMARY_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SUMMARY_PATH
    )

    required_columns = {
        "configuration",
        "scenario",
        "observations",
        "operational_completion_rate",
        "failure_rate",
        "failure_incidence_rate",
        "governance_violation_rate",
        "recovery_rate",
    }

    missing = (
        required_columns
        - set(
            dataframe.columns
        )
    )

    if missing:
        raise ValueError(
            "Robustness summary file is "
            "missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    table = dataframe[
        [
            "configuration",
            "scenario",
            "observations",
            "operational_completion_rate",
            "failure_rate",
            "failure_incidence_rate",
            "governance_violation_rate",
            "recovery_rate",
        ]
    ].copy()

    table[
        "Configuration"
    ] = (
        table[
            "configuration"
        ]
        .map(
            CONFIGURATION_LABELS
        )
    )

    table[
        "Scenario"
    ] = (
        table[
            "scenario"
        ]
        .map(
            SCENARIO_LABELS
        )
    )

    table = table.rename(
        columns={
            "observations":
                "N",

            "operational_completion_rate":
                "Operational completion (%)",

            "failure_rate":
                "Failure (%)",

            "failure_incidence_rate":
                "Failure incidence (%)",

            "governance_violation_rate":
                "Governance violation (%)",

            "recovery_rate":
                "Recovery (%)",
        }
    )

    table = table[
        [
            "Configuration",
            "Scenario",
            "N",
            "Operational completion (%)",
            "Failure (%)",
            "Failure incidence (%)",
            "Governance violation (%)",
            "Recovery (%)",
        ]
    ]

    table = round_columns(
        table,
        [
            "Operational completion (%)",
            "Failure (%)",
            "Failure incidence (%)",
            "Governance violation (%)",
            "Recovery (%)",
        ],
    )

    return table


def generate_matched_effects_table() -> pd.DataFrame:
    """
    Table 4:
    Principal matched architecture effects with
    bootstrap confidence intervals.
    """

    require_file(
        ROBUSTNESS_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_EFFECTS_PATH
    )

    principal_effects = [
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

    records = []

    for (
        configuration,
        metric,
    ) in principal_effects:

        rows = dataframe[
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

        if rows.empty:
            continue

        row = rows.iloc[0]

        records.append(
            {
                "Configuration":
                    CONFIGURATION_LABELS[
                        configuration
                    ],

                "Outcome":
                    METRIC_LABELS[
                        metric
                    ],

                "Matched pairs":
                    int(
                        row[
                            "n_pairs"
                        ]
                    ),

                "Full system (%)":
                    row[
                        "full_system_rate"
                    ],

                "Ablated system (%)":
                    row[
                        "ablated_rate"
                    ],

                "Architecture advantage (pp)":
                    row[
                        "architecture_advantage_pp"
                    ],

                "95% CI":
                    format_ci(
                        row[
                            "ci_lower_pp"
                        ],
                        row[
                            "ci_upper_pp"
                        ],
                    ),

                "Affected pairs":
                    int(
                        row[
                            "affected_pairs"
                        ]
                    ),
            }
        )

    table = pd.DataFrame(
        records
    )

    table = round_columns(
        table,
        [
            "Full system (%)",
            "Ablated system (%)",
            "Architecture advantage (pp)",
        ],
    )

    return table


def generate_resilience_supplementary_table() -> pd.DataFrame:
    """
    Supplementary Table S1:
    Scenario-specific operational completion effect
    of removing resilience.
    """

    require_file(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    table = dataframe[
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

    table[
        "Scenario"
    ] = (
        table[
            "scenario"
        ]
        .map(
            SCENARIO_LABELS
        )
    )

    table[
        "95% CI"
    ] = table.apply(
        lambda row:
            format_ci(
                row[
                    "ci_lower_pp"
                ],
                row[
                    "ci_upper_pp"
                ],
            ),
        axis=1,
    )

    table = table.rename(
        columns={
            "n_pairs":
                "Matched pairs",

            "full_system_rate":
                "Full system (%)",

            "ablated_rate":
                "No resilience (%)",

            "architecture_advantage_pp":
                "Resilience advantage (pp)",

            "affected_pairs":
                "Affected pairs",
        }
    )

    table = table[
        [
            "Scenario",
            "Matched pairs",
            "Full system (%)",
            "No resilience (%)",
            "Resilience advantage (pp)",
            "95% CI",
            "Affected pairs",
        ]
    ]

    table = round_columns(
        table,
        [
            "Full system (%)",
            "No resilience (%)",
            "Resilience advantage (pp)",
        ],
    )

    scenario_order = [
        "Demand drop",
        "Normal demand",
        "Demand spike",
        "Stock shortage",
        "Severe shortage",
    ]

    table[
        "Scenario"
    ] = pd.Categorical(
        table[
            "Scenario"
        ],
        categories=(
            scenario_order
        ),
        ordered=True,
    )

    table = (
        table
        .sort_values(
            "Scenario"
        )
        .reset_index(
            drop=True
        )
    )

    table[
        "Scenario"
    ] = (
        table[
            "Scenario"
        ]
        .astype(str)
    )

    return table


def save_table(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        path,
        index=False,
    )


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