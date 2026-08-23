from __future__ import annotations

from pathlib import Path

import pandas as pd


CONFIGURATIONS = [
    "FULL_SYSTEM",
    "NO_COORDINATION",
    "NO_GOVERNANCE",
    "NO_RESILIENCE",
    "SINGLE_AGENT",
]

SCENARIOS = [
    "NORMAL_DEMAND",
    "DEMAND_SPIKE",
    "DEMAND_DROP",
    "STOCK_SHORTAGE",
    "SEVERE_SHORTAGE",
]


REQUIRED_COLUMNS = {
    "configuration",
    "scenario",
    "sku",
    "forecast",
    "reorder_point",
    "order_required",
    "quantity",
    "governance_enabled",
    "governance_required",
    "governance_checked",
    "governance_violation",
    "approval_required",
    "approval",
    "execution",
    "failure_condition",
    "status",
    "recovered",
}


def _to_bool(
    value,
) -> bool:
    """
    Convert common CSV boolean representations
    into Python booleans.
    """

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return bool(value)

    return (
        str(value)
        .strip()
        .lower()
        in {
            "true",
            "1",
            "yes",
            "y",
        }
    )


def _normalise_types(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalise raw CSV column types.
    """

    dataframe = dataframe.copy()

    boolean_columns = [
        "order_required",
        "governance_enabled",
        "governance_required",
        "governance_checked",
        "governance_violation",
        "approval_required",
        "failure_condition",
        "recovered",
    ]

    for column in boolean_columns:

        if column in dataframe.columns:

            dataframe[column] = (
                dataframe[column]
                .map(_to_bool)
            )

    numeric_columns = [
        "forecast",
        "reorder_point",
        "quantity",
    ]

    for column in numeric_columns:

        if column in dataframe.columns:

            dataframe[column] = (
                pd.to_numeric(
                    dataframe[column],
                    errors="coerce",
                )
            )

    return dataframe


def load_ablation_results(
    path: str | Path,
) -> pd.DataFrame:
    """
    Load and validate raw ablation results.
    """

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Ablation results file not found: "
            f"{path}"
        )

    dataframe = pd.read_csv(
        path
    )

    missing_columns = (
        REQUIRED_COLUMNS
        - set(dataframe.columns)
    )

    if missing_columns:

        raise ValueError(
            "Ablation results are missing "
            "required columns: "
            + ", ".join(
                sorted(
                    missing_columns
                )
            )
        )

    return _normalise_types(
        dataframe
    )


def _rate(
    numerator: int | float,
    denominator: int | float,
) -> float:
    """
    Return a percentage in the range 0–100.
    """

    if denominator == 0:
        return 0.0

    return float(
        numerator
        / denominator
        * 100.0
    )


def _safe_difference(
    value,
    baseline,
):
    """
    Return value - baseline while preserving
    undefined values.
    """

    if (
        pd.isna(value)
        or pd.isna(baseline)
    ):
        return None

    return float(
        value
        - baseline
    )


def _governance_decision_is_compliant(
    row: pd.Series,
) -> bool:
    """
    Determine whether a governance-required
    decision was handled correctly.

    Only decisions that objectively require
    governance intervention can count as
    governance-compliant.

    A compliant decision requires:

    - governance to be enabled;
    - governance to be checked; and
    - the human-approval gate to be triggered.
    """

    if not bool(
        row["governance_required"]
    ):
        return False

    if not bool(
        row["governance_enabled"]
    ):
        return False

    if not bool(
        row["governance_checked"]
    ):
        return False

    approval = (
        str(
            row["approval"]
        )
        .strip()
        .upper()
    )

    return (
        approval
        == "HUMAN_APPROVAL_REQUIRED"
    )


def _calculate_group_metrics(
    group: pd.DataFrame,
    configuration: str,
    scenario: str,
) -> dict:
    """
    Calculate operational metrics for one
    configuration/scenario group.
    """

    total = len(group)

    if total == 0:

        return {
            "configuration": configuration,
            "scenario": scenario,
            "observations": 0,
        }

    # ---------------------------------------------------------
    # Operational outcome
    # ---------------------------------------------------------

    successful = (
        group["status"]
        .astype(str)
        .str.upper()
        .eq("SUCCESS")
        .sum()
    )

    failed = (
        group["status"]
        .astype(str)
        .str.upper()
        .eq("FAILED")
        .sum()
    )
    recovered_operations = (
    group["status"]
    .astype(str)
    .str.upper()
    .eq("RECOVERED")
    .sum()
    )
    completed_operations = (
        successful
        + recovered_operations
    )
    # ---------------------------------------------------------
    # Inventory/order behaviour
    # ---------------------------------------------------------

    orders_required = (
        group["order_required"]
        .sum()
    )

    # ---------------------------------------------------------
    # Coordination
    # ---------------------------------------------------------

    coordinated = (
        group["execution"]
        .astype(str)
        .str.upper()
        .eq("COORDINATED")
        .sum()
    )

    direct = (
        group["execution"]
        .astype(str)
        .str.upper()
        .eq("DIRECT")
        .sum()
    )

    # ---------------------------------------------------------
    # Governance
    # ---------------------------------------------------------

    governance_enabled_count = (
        group[
            "governance_enabled"
        ]
        .sum()
    )

    governance_required_count = (
        group[
            "governance_required"
        ]
        .sum()
    )

    governance_checked_count = (
        group[
            "governance_checked"
        ]
        .sum()
    )

    governance_violations = (
        group[
            "governance_violation"
        ]
        .sum()
    )

    approval_required_count = (
        group[
            "approval_required"
        ]
        .sum()
    )

    governance_compliant = (
        group.apply(
            _governance_decision_is_compliant,
            axis=1,
        )
        .sum()
    )

    # ---------------------------------------------------------
    # Resilience
    # ---------------------------------------------------------

    failure_conditions = (
        group[
            "failure_condition"
        ]
        .sum()
    )

    recovered_failures = (
        group.loc[
            group[
                "failure_condition"
            ],
            "recovered",
        ]
        .sum()
    )

    unrecovered_failures = (
        group.loc[
            group[
                "failure_condition"
            ],
            "recovered",
        ]
        .eq(False)
        .sum()
    )

    # ---------------------------------------------------------
    # Final metric record
    # ---------------------------------------------------------

    return {
        "configuration":
            configuration,

        "scenario":
            scenario,

        "observations":
            int(total),

        # Operational outcome
        "successful_operations":
    int(successful),

"recovered_operations":
    int(recovered_operations),

"completed_operations":
    int(completed_operations),

"failed_operations":
    int(failed),

"nominal_success_rate":
    _rate(
        successful,
        total,
    ),

"operational_completion_rate":
    _rate(
        completed_operations,
        total,
    ),

"failure_rate":
    _rate(
        failed,
        total,
    ),

        # Inventory/order behaviour
        "orders_required":
            int(
                orders_required
            ),

        "order_decision_rate":
            _rate(
                orders_required,
                total,
            ),

        "mean_order_quantity":
            float(
                group[
                    "quantity"
                ].mean()
            ),

        # Coordination
        "coordinated_executions":
            int(coordinated),

        "direct_executions":
            int(direct),

        "coordination_rate":
            _rate(
                coordinated,
                total,
            ),

        "direct_execution_rate":
            _rate(
                direct,
                total,
            ),

        # Governance
        "governance_enabled_decisions":
            int(
                governance_enabled_count
            ),

        "governance_control_coverage_rate":
            _rate(
                governance_checked_count,
                total,
            ),

        "governance_required_decisions":
            int(
                governance_required_count
            ),

        "governance_required_rate":
            _rate(
                governance_required_count,
                total,
            ),

        "approval_required":
            int(
                approval_required_count
            ),

        "approval_required_rate":
            _rate(
                approval_required_count,
                total,
            ),

        "governance_compliant_decisions":
            int(
                governance_compliant
            ),

        "governance_compliance_rate":
            (
                _rate(
                    governance_compliant,
                    governance_required_count,
                )
                if governance_required_count
                else None
            ),

        "governance_violations":
            int(
                governance_violations
            ),

        "governance_violation_rate":
            (
                _rate(
                    governance_violations,
                    governance_required_count,
                )
                if governance_required_count
                else None
            ),

        # Resilience
        "failure_conditions":
            int(
                failure_conditions
            ),

        "failure_incidence_rate":
            _rate(
                failure_conditions,
                total,
            ),

        "recovered_failures":
            int(
                recovered_failures
            ),

        "unrecovered_failures":
            int(
                unrecovered_failures
            ),

        "recovery_rate":
            (
                _rate(
                    recovered_failures,
                    failure_conditions,
                )
                if failure_conditions
                else None
            ),

        "unrecovered_failure_rate":
            (
                _rate(
                    unrecovered_failures,
                    failure_conditions,
                )
                if failure_conditions
                else None
            ),
    }


def calculate_operational_metrics(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate configuration-level operational
    metrics.
    """

    records: list[dict] = []

    for (
        configuration,
        group,
    ) in dataframe.groupby(
        "configuration",
        sort=False,
    ):

        records.append(
            _calculate_group_metrics(
                group=group,
                configuration=configuration,
                scenario="ALL",
            )
        )

    return pd.DataFrame(
        records
    )


def calculate_scenario_metrics(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate configuration × scenario
    operational metrics.
    """

    records: list[dict] = []

    grouped = dataframe.groupby(
        [
            "configuration",
            "scenario",
        ],
        sort=False,
    )

    for (
        configuration,
        scenario,
    ), group in grouped:

        records.append(
            _calculate_group_metrics(
                group=group,
                configuration=configuration,
                scenario=scenario,
            )
        )

    return pd.DataFrame(
        records
    )


def calculate_ablation_effects(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare each ablated configuration with
    FULL_SYSTEM within the same scenario.

    Deltas are expressed in percentage points
    for rate metrics.
    """

    full_system = (
        metrics[
            metrics[
                "configuration"
            ]
            == "FULL_SYSTEM"
        ]
        .set_index(
            "scenario"
        )
    )

    records: list[dict] = []

    for _, row in metrics.iterrows():

        configuration = (
            row[
                "configuration"
            ]
        )

        scenario = (
            row[
                "scenario"
            ]
        )

        if (
            configuration
            == "FULL_SYSTEM"
        ):
            continue

        if (
            scenario
            not in full_system.index
        ):
            continue

        baseline = (
            full_system.loc[
                scenario
            ]
        )

        records.append(
            {
                "configuration":
                    configuration,

                "scenario":
                    scenario,

                "nominal_success_rate_delta":
    _safe_difference(
        row[
            "nominal_success_rate"
        ],
        baseline[
            "nominal_success_rate"
        ],
    ),

"operational_completion_rate_delta":
    _safe_difference(
        row[
            "operational_completion_rate"
        ],
        baseline[
            "operational_completion_rate"
        ],
    ),

                "failure_rate_delta":
                    _safe_difference(
                        row[
                            "failure_rate"
                        ],
                        baseline[
                            "failure_rate"
                        ],
                    ),

                "coordination_rate_delta":
                    _safe_difference(
                        row[
                            "coordination_rate"
                        ],
                        baseline[
                            "coordination_rate"
                        ],
                    ),

                "governance_control_coverage_rate_delta":
                    _safe_difference(
                        row[
                            "governance_control_coverage_rate"
                        ],
                        baseline[
                            "governance_control_coverage_rate"
                        ],
                    ),

                "governance_compliance_rate_delta":
                    _safe_difference(
                        row[
                            "governance_compliance_rate"
                        ],
                        baseline[
                            "governance_compliance_rate"
                        ],
                    ),

                "governance_violation_rate_delta":
                    _safe_difference(
                        row[
                            "governance_violation_rate"
                        ],
                        baseline[
                            "governance_violation_rate"
                        ],
                    ),

                "recovery_rate_delta":
                    _safe_difference(
                        row[
                            "recovery_rate"
                        ],
                        baseline[
                            "recovery_rate"
                        ],
                    ),

                "order_decision_rate_delta":
                    _safe_difference(
                        row[
                            "order_decision_rate"
                        ],
                        baseline[
                            "order_decision_rate"
                        ],
                    ),

                "mean_order_quantity_delta":
                    _safe_difference(
                        row[
                            "mean_order_quantity"
                        ],
                        baseline[
                            "mean_order_quantity"
                        ],
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


def validate_experiment_structure(
    dataframe: pd.DataFrame,
) -> dict:
    """
    Validate configurations, scenarios and
    expected experiment structure.
    """

    observed_configurations = set(
        dataframe[
            "configuration"
        ].unique()
    )

    observed_scenarios = set(
        dataframe[
            "scenario"
        ].unique()
    )

    expected_configurations = set(
        CONFIGURATIONS
    )

    expected_scenarios = set(
        SCENARIOS
    )

    missing_configurations = (
        expected_configurations
        - observed_configurations
    )

    unexpected_configurations = (
        observed_configurations
        - expected_configurations
    )

    missing_scenarios = (
        expected_scenarios
        - observed_scenarios
    )

    unexpected_scenarios = (
        observed_scenarios
        - expected_scenarios
    )

    valid = not any(
        [
            missing_configurations,
            unexpected_configurations,
            missing_scenarios,
            unexpected_scenarios,
        ]
    )

    return {
        "valid":
            valid,

        "observed_configurations":
            sorted(
                observed_configurations
            ),

        "observed_scenarios":
            sorted(
                observed_scenarios
            ),

        "missing_configurations":
            sorted(
                missing_configurations
            ),

        "unexpected_configurations":
            sorted(
                unexpected_configurations
            ),

        "missing_scenarios":
            sorted(
                missing_scenarios
            ),

        "unexpected_scenarios":
            sorted(
                unexpected_scenarios
            ),
    }


def save_metrics(
    metrics: pd.DataFrame,
    path: str | Path,
) -> None:
    """
    Save an operational metrics dataframe.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        path,
        index=False,
    )


if __name__ == "__main__":

    project_root = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    input_path = (
        project_root
        / "experiments"
        / "results"
        / "ablation_results.csv"
    )

    output_path = (
        project_root
        / "experiments"
        / "results"
        / "operational_metrics.csv"
    )

    dataframe = (
        load_ablation_results(
            input_path
        )
    )

    validation = (
        validate_experiment_structure(
            dataframe
        )
    )

    if not validation["valid"]:

        raise ValueError(
            "Experiment structure "
            "validation failed: "
            f"{validation}"
        )

    metrics = (
        calculate_operational_metrics(
            dataframe
        )
    )

    save_metrics(
        metrics,
        output_path,
    )

    print(
        "\nOperational metrics generated."
    )

    print()

    print(
        metrics.to_string(
            index=False
        )
    )

    print(
        f"\nResults saved to: "
        f"{output_path}"
    )