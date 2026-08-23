from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.statistics.bootstrap import (
    clustered_paired_bootstrap,
)


REFERENCE_CONFIGURATION = (
    "FULL_SYSTEM"
)


ABLATION_CONFIGURATIONS = [
    "NO_COORDINATION",
    "NO_GOVERNANCE",
    "NO_RESILIENCE",
    "SINGLE_AGENT",
]


METRIC_DEFINITIONS = {
    "operational_completion": {
        "higher_is_better": True,
        "failure_only": False,
    },
    "unrecovered_failure": {
        "higher_is_better": False,
        "failure_only": False,
    },
    "coordination": {
        "higher_is_better": True,
        "failure_only": False,
    },
    "governance_coverage": {
        "higher_is_better": True,
        "failure_only": False,
    },
    "governance_compliance": {
        "higher_is_better": True,
        "failure_only": False,
    },
    "governance_violation": {
        "higher_is_better": False,
        "failure_only": False,
    },
    "recovery": {
        "higher_is_better": True,
        "failure_only": True,
    },
}


def prepare_analysis_data(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert raw experiment records into binary
    operational outcome indicators.
    """

    dataframe = dataframe.copy()

    status = (
        dataframe["status"]
        .astype(str)
        .str.upper()
    )

    execution = (
        dataframe["execution"]
        .astype(str)
        .str.upper()
    )

    dataframe[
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

    dataframe[
        "unrecovered_failure"
    ] = (
        status.eq(
            "FAILED"
        )
        .astype(float)
    )

    dataframe[
        "coordination"
    ] = (
        execution.eq(
            "COORDINATED"
        )
        .astype(float)
    )

    dataframe[
        "governance_coverage"
    ] = (
        dataframe[
            "governance_checked"
        ]
        .astype(bool)
        .astype(float)
    )

    dataframe[
        "governance_violation"
    ] = (
        dataframe[
            "governance_violation"
        ]
        .astype(bool)
        .astype(float)
    )

    dataframe[
        "recovery"
    ] = (
        dataframe[
            "recovered"
        ]
        .astype(bool)
        .astype(float)
    )

    dataframe[
        "governance_compliance"
    ] = dataframe.apply(
        _governance_compliance_indicator,
        axis=1,
    )

    return dataframe


def _governance_compliance_indicator(
    row: pd.Series,
) -> float:
    """
    Return governance compliance for decisions that
    objectively require governance.

    Non-governance-required decisions are undefined
    rather than being counted as automatically compliant.
    """

    if not bool(
        row["governance_required"]
    ):
        return float("nan")

    if not bool(
        row["governance_enabled"]
    ):
        return 0.0

    if not bool(
        row["governance_checked"]
    ):
        return 0.0

    approval = (
        str(
            row["approval"]
        )
        .strip()
        .upper()
    )

    if (
        approval
        == "HUMAN_APPROVAL_REQUIRED"
    ):
        return 1.0

    return 0.0


def build_paired_dataset(
    dataframe: pd.DataFrame,
    *,
    ablation_configuration: str,
    metric: str,
) -> pd.DataFrame:
    """
    Pair FULL_SYSTEM and one ablated configuration
    on scenario × SKU.
    """

    if metric not in METRIC_DEFINITIONS:
        raise ValueError(
            f"Unknown metric: {metric}"
        )

    working = dataframe.copy()

    definition = (
        METRIC_DEFINITIONS[
            metric
        ]
    )

    if definition["failure_only"]:

        working = working[
            working[
                "failure_condition"
            ].astype(bool)
        ]

    reference = (
        working[
            working[
                "configuration"
            ]
            == REFERENCE_CONFIGURATION
        ][
            [
                "scenario",
                "sku",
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
                "scenario",
                "sku",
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
        on=[
            "scenario",
            "sku",
        ],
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

    if definition["higher_is_better"]:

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


def analyse_paired_ablation(
    dataframe: pd.DataFrame,
    *,
    ablation_configuration: str,
    metric: str,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """
    Calculate a paired ablation effect relative to
    FULL_SYSTEM.
    """

    paired = build_paired_dataset(
        dataframe,
        ablation_configuration=(
            ablation_configuration
        ),
        metric=metric,
    )

    if paired.empty:

        return {
            "configuration":
                ablation_configuration,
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
            "raw_difference_pp":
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

    full_mean = float(
        paired[
            "full_system_value"
        ].mean()
    )

    ablated_mean = float(
        paired[
            "ablated_value"
        ].mean()
    )

    raw_difference = (
        full_mean
        - ablated_mean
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

        "metric":
            metric,

        "n_pairs":
            int(
                len(paired)
            ),

        "n_skus":
            int(
                paired["sku"]
                .nunique()
            ),

        "full_system_rate":
            full_mean
            * 100.0,

        "ablated_rate":
            ablated_mean
            * 100.0,

        "raw_difference_pp":
            raw_difference
            * 100.0,

        "architecture_advantage_pp":
            interval.estimate
            * 100.0,

        "ci_lower_pp":
            interval.lower
            * 100.0,

        "ci_upper_pp":
            interval.upper
            * 100.0,

        "affected_pairs":
            affected_pairs,

        "confidence_level":
            interval.confidence_level,

        "bootstrap_samples":
            interval.bootstrap_samples,
    }


def run_paired_ablation_analysis(
    dataframe: pd.DataFrame,
    *,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Run all predefined paired ablation contrasts.
    """

    prepared = (
        prepare_analysis_data(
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

            result = (
                analyse_paired_ablation(
                    prepared,
                    ablation_configuration=(
                        configuration
                    ),
                    metric=metric,
                    n_bootstrap=(
                        n_bootstrap
                    ),
                    confidence_level=(
                        confidence_level
                    ),
                    random_seed=(
                        random_seed
                    ),
                )
            )

            records.append(
                result
            )

    return pd.DataFrame(
        records
    )


def build_statistical_summary(
    paired_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a compact publication-oriented summary.
    """

    summary = (
        paired_results[
            [
                "configuration",
                "metric",
                "n_pairs",
                "n_skus",
                "full_system_rate",
                "ablated_rate",
                "raw_difference_pp",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "affected_pairs",
            ]
        ]
        .copy()
    )

    return summary


def build_bootstrap_summary(
    paired_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract bootstrap confidence intervals.
    """

    return (
        paired_results[
            [
                "configuration",
                "metric",
                "architecture_advantage_pp",
                "ci_lower_pp",
                "ci_upper_pp",
                "confidence_level",
                "bootstrap_samples",
            ]
        ]
        .copy()
    )


def save_analysis(
    dataframe: pd.DataFrame,
    path: str | Path,
) -> None:
    """
    Save statistical output to CSV.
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