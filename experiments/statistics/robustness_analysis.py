from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.statistics.bootstrap import (
    clustered_paired_bootstrap,
)


REFERENCE_CONFIGURATION = "FULL_SYSTEM"


ABLATION_CONFIGURATIONS = [
    "NO_COORDINATION",
    "NO_GOVERNANCE",
    "NO_RESILIENCE",
    "SINGLE_AGENT",
]


PAIRING_COLUMNS = [
    "scenario",
    "sku",
    "replication",
]


METRIC_DEFINITIONS = {
    "operational_completion": {
        "higher_is_better": True,
        "failure_only": False,
        "governance_required_only": False,
    },
    "unrecovered_failure": {
        "higher_is_better": False,
        "failure_only": False,
        "governance_required_only": False,
    },
    "coordination": {
        "higher_is_better": True,
        "failure_only": False,
        "governance_required_only": False,
    },
    "governance_coverage": {
        "higher_is_better": True,
        "failure_only": False,
        "governance_required_only": False,
    },
    "governance_compliance": {
        "higher_is_better": True,
        "failure_only": False,
        "governance_required_only": True,
    },
    "governance_violation": {
        "higher_is_better": False,
        "failure_only": False,
        "governance_required_only": False,
    },
    "recovery": {
        "higher_is_better": True,
        "failure_only": True,
        "governance_required_only": False,
    },
}


def _to_bool(
    value,
) -> bool:
    """
    Convert common boolean representations
    into Python booleans.
    """

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(
        value,
        (int, float),
    ):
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


def validate_robustness_structure(
    dataframe: pd.DataFrame,
) -> dict:
    """
    Validate the matched stochastic experiment.

    Each scenario × SKU × replication environment
    should contain exactly one observation for every
    architecture configuration.
    """

    required_columns = {
        "configuration",
        "scenario",
        "sku",
        "replication",
        "status",
        "execution",
        "failure_condition",
        "recovered",
        "governance_enabled",
        "governance_required",
        "governance_checked",
        "governance_violation",
        "approval",
        "forecast",
        "stochastic_stock",
    }

    missing_columns = (
        required_columns
        - set(
            dataframe.columns
        )
    )

    if missing_columns:

        return {
            "valid": False,
            "missing_columns": sorted(
                missing_columns
            ),
            "duplicate_pairs": 0,
            "incomplete_matched_environments": 0,
            "environment_mismatches": 0,
        }

    expected_configurations = (
        {
            REFERENCE_CONFIGURATION,
            *ABLATION_CONFIGURATIONS,
        }
    )

    duplicates = (
        dataframe
        .duplicated(
            subset=[
                *PAIRING_COLUMNS,
                "configuration",
            ],
            keep=False,
        )
        .sum()
    )

    incomplete = 0
    mismatches = 0

    grouped = dataframe.groupby(
        PAIRING_COLUMNS,
        sort=False,
    )

    for _, group in grouped:

        observed = set(
            group[
                "configuration"
            ]
        )

        if (
            observed
            != expected_configurations
        ):
            incomplete += 1
            continue

        # Common-random-number validation:
        # every architecture must experience the
        # same environmental shock.
        if (
            group[
                "failure_condition"
            ]
            .map(_to_bool)
            .nunique()
            != 1
        ):
            mismatches += 1
            continue

        if (
            group[
                "stochastic_stock"
            ]
            .nunique()
            != 1
        ):
            mismatches += 1
            continue

        if (
            group[
                "forecast"
            ]
            .nunique()
            != 1
        ):
            mismatches += 1

    valid = (
        missing_columns
        == set()
        and duplicates == 0
        and incomplete == 0
        and mismatches == 0
    )

    return {
        "valid":
            valid,

        "missing_columns":
            sorted(
                missing_columns
            ),

        "duplicate_pairs":
            int(
                duplicates
            ),

        "incomplete_matched_environments":
            int(
                incomplete
            ),

        "environment_mismatches":
            int(
                mismatches
            ),

        "matched_environments":
            int(
                dataframe[
                    PAIRING_COLUMNS
                ]
                .drop_duplicates()
                .shape[0]
            ),
    }


def prepare_robustness_data(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create operational indicators from raw
    stochastic simulation results.
    """

    working = dataframe.copy()

    boolean_columns = [
        "failure_condition",
        "recovered",
        "governance_enabled",
        "governance_required",
        "governance_checked",
        "governance_violation",
    ]

    for column in boolean_columns:

        working[column] = (
            working[column]
            .map(_to_bool)
        )

    status = (
        working[
            "status"
        ]
        .astype(str)
        .str.upper()
    )

    execution = (
        working[
            "execution"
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
        .astype(float)
    )

    working[
        "unrecovered_failure"
    ] = (
        status.eq(
            "FAILED"
        )
        .astype(float)
    )

    working[
        "coordination"
    ] = (
        execution.eq(
            "COORDINATED"
        )
        .astype(float)
    )

    working[
        "governance_coverage"
    ] = (
        working[
            "governance_checked"
        ]
        .astype(float)
    )

    working[
        "governance_violation"
    ] = (
        working[
            "governance_violation"
        ]
        .astype(float)
    )

    working[
        "recovery"
    ] = (
        working[
            "recovered"
        ]
        .astype(float)
    )

    working[
        "governance_compliance"
    ] = working.apply(
        _governance_compliance_indicator,
        axis=1,
    )

    return working


def _governance_compliance_indicator(
    row: pd.Series,
) -> float:
    """
    Governance compliance is defined only for
    decisions that objectively require governance.
    """

    if not bool(
        row[
            "governance_required"
        ]
    ):
        return float(
            "nan"
        )

    if not bool(
        row[
            "governance_enabled"
        ]
    ):
        return 0.0

    if not bool(
        row[
            "governance_checked"
        ]
    ):
        return 0.0

    approval = (
        str(
            row["approval"]
        )
        .strip()
        .upper()
    )

    return float(
        approval
        == "HUMAN_APPROVAL_REQUIRED"
    )


def build_matched_robustness_pairs(
    dataframe: pd.DataFrame,
    *,
    ablation_configuration: str,
    metric: str,
    scenario: str | None = None,
) -> pd.DataFrame:
    """
    Pair FULL_SYSTEM with one ablated architecture
    under identical stochastic environments.
    """

    if (
        ablation_configuration
        not in ABLATION_CONFIGURATIONS
    ):
        raise ValueError(
            "Unknown ablation configuration: "
            f"{ablation_configuration}"
        )

    if metric not in METRIC_DEFINITIONS:
        raise ValueError(
            f"Unknown metric: {metric}"
        )

    working = dataframe.copy()

    if scenario is not None:

        working = working[
            working[
                "scenario"
            ]
            == scenario
        ]

    definition = (
        METRIC_DEFINITIONS[
            metric
        ]
    )

    if definition[
        "failure_only"
    ]:

        working = working[
            working[
                "failure_condition"
            ]
        ]

    if definition[
        "governance_required_only"
    ]:

        working = working[
            working[
                "governance_required"
            ]
        ]

    reference = (
        working[
            working[
                "configuration"
            ]
            == REFERENCE_CONFIGURATION
        ][
            [
                *PAIRING_COLUMNS,
                metric,
            ]
        ]
        .rename(
            columns={
                metric:
                    "full_system_value"
            }
        )
    )

    ablated = (
        working[
            working[
                "configuration"
            ]
            == ablation_configuration
        ][
            [
                *PAIRING_COLUMNS,
                metric,
            ]
        ]
        .rename(
            columns={
                metric:
                    "ablated_value"
            }
        )
    )

    paired = reference.merge(
        ablated,
        on=PAIRING_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    paired = paired.dropna(
        subset=[
            "full_system_value",
            "ablated_value",
        ]
    )

    paired[
        "raw_difference"
    ] = (
        paired[
            "full_system_value"
        ]
        - paired[
            "ablated_value"
        ]
    )

    if definition[
        "higher_is_better"
    ]:

        paired[
            "architecture_advantage"
        ] = (
            paired[
                "raw_difference"
            ]
        )

    else:

        paired[
            "architecture_advantage"
        ] = (
            -paired[
                "raw_difference"
            ]
        )

    return paired


def analyse_robustness_contrast(
    dataframe: pd.DataFrame,
    *,
    ablation_configuration: str,
    metric: str,
    scenario: str | None = None,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """
    Estimate one matched robustness contrast.

    Confidence intervals are obtained by resampling
    SKU clusters while retaining their complete
    scenario/replication structure.
    """

    paired = (
        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                ablation_configuration
            ),
            metric=metric,
            scenario=scenario,
        )
    )

    scenario_label = (
        scenario
        if scenario is not None
        else "ALL"
    )

    if paired.empty:

        return {
            "configuration":
                ablation_configuration,

            "scenario":
                scenario_label,

            "metric":
                metric,

            "n_pairs":
                0,

            "n_skus":
                0,

            "full_system_rate":
                None,

            "ablated_rate":
                None,

            "architecture_advantage_pp":
                None,

            "ci_lower_pp":
                None,

            "ci_upper_pp":
                None,

            "affected_pairs":
                0,
        }

    interval = (
        clustered_paired_bootstrap(
            paired,
            difference_column=(
                "architecture_advantage"
            ),
            cluster_column="sku",
            n_bootstrap=n_bootstrap,
            confidence_level=(
                confidence_level
            ),
            random_seed=random_seed,
        )
    )

    full_system_rate = float(
        paired[
            "full_system_value"
        ].mean()
        * 100.0
    )

    ablated_rate = float(
        paired[
            "ablated_value"
        ].mean()
        * 100.0
    )

    affected_pairs = int(
        (
            paired[
                "full_system_value"
            ]
            != paired[
                "ablated_value"
            ]
        )
        .sum()
    )

    return {
        "configuration":
            ablation_configuration,

        "scenario":
            scenario_label,

        "metric":
            metric,

        "n_pairs":
            int(
                len(paired)
            ),

        "n_skus":
            int(
                paired[
                    "sku"
                ]
                .nunique()
            ),

        "full_system_rate":
            full_system_rate,

        "ablated_rate":
            ablated_rate,

        "architecture_advantage_pp":
            float(
                interval.estimate
                * 100.0
            ),

        "ci_lower_pp":
            float(
                interval.lower
                * 100.0
            ),

        "ci_upper_pp":
            float(
                interval.upper
                * 100.0
            ),

        "affected_pairs":
            affected_pairs,

        "affected_pair_rate":
            float(
                affected_pairs
                / len(paired)
                * 100.0
            ),

        "confidence_level":
            float(
                interval.confidence_level
            ),

        "bootstrap_samples":
            int(
                interval.bootstrap_samples
            ),
    }


def run_scenario_robustness_analysis(
    dataframe: pd.DataFrame,
    *,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Run matched ablation contrasts independently
    within each scenario.
    """

    prepared = (
        prepare_robustness_data(
            dataframe
        )
    )

    scenarios = (
        prepared[
            "scenario"
        ]
        .drop_duplicates()
        .tolist()
    )

    records: list[dict] = []

    for scenario in scenarios:

        for configuration in (
            ABLATION_CONFIGURATIONS
        ):

            for metric in (
                METRIC_DEFINITIONS
            ):

                records.append(
                    analyse_robustness_contrast(
                        prepared,
                        ablation_configuration=(
                            configuration
                        ),
                        metric=metric,
                        scenario=scenario,
                        n_bootstrap=n_bootstrap,
                        confidence_level=(
                            confidence_level
                        ),
                        random_seed=random_seed,
                    )
                )

    return pd.DataFrame(
        records
    )


def run_overall_robustness_analysis(
    dataframe: pd.DataFrame,
    *,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Run overall matched contrasts across all
    stochastic scenarios.
    """

    prepared = (
        prepare_robustness_data(
            dataframe
        )
    )

    records: list[dict] = []

    for configuration in (
        ABLATION_CONFIGURATIONS
    ):

        for metric in (
            METRIC_DEFINITIONS
        ):

            records.append(
                analyse_robustness_contrast(
                    prepared,
                    ablation_configuration=(
                        configuration
                    ),
                    metric=metric,
                    scenario=None,
                    n_bootstrap=n_bootstrap,
                    confidence_level=(
                        confidence_level
                    ),
                    random_seed=random_seed,
                )
            )

    return pd.DataFrame(
        records
    )


def build_confidence_interval_table(
    overall_results: pd.DataFrame,
    scenario_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce a compact confidence-interval table
    suitable for downstream reporting.
    """

    combined = pd.concat(
        [
            overall_results,
            scenario_results,
        ],
        ignore_index=True,
    )

    return (
        combined[
            [
                "configuration",
                "scenario",
                "metric",
                "n_pairs",
                "n_skus",
                "full_system_rate",
                "ablated_rate",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "affected_pairs",
                "affected_pair_rate",
                "confidence_level",
                "bootstrap_samples",
            ]
        ]
        .copy()
    )


def save_results(
    dataframe: pd.DataFrame,
    path: str | Path,
) -> None:
    """
    Save robustness statistical results.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        path,
        index=False,
    )