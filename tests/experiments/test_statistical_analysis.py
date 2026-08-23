from __future__ import annotations

import pandas as pd
import pytest

from experiments.statistics.bootstrap import (
    clustered_paired_bootstrap,
)

from experiments.statistics.statistical_analysis import (
    build_paired_dataset,
    prepare_analysis_data,
)


def _sample_dataframe() -> pd.DataFrame:

    return pd.DataFrame(
        [
            {
                "configuration":
                    "FULL_SYSTEM",
                "scenario":
                    "SEVERE_SHORTAGE",
                "sku":
                    "SKU-001",
                "status":
                    "RECOVERED",
                "execution":
                    "COORDINATED",
                "governance_enabled":
                    True,
                "governance_required":
                    True,
                "governance_checked":
                    True,
                "governance_violation":
                    False,
                "approval":
                    "HUMAN_APPROVAL_REQUIRED",
                "failure_condition":
                    True,
                "recovered":
                    True,
            },
            {
                "configuration":
                    "NO_RESILIENCE",
                "scenario":
                    "SEVERE_SHORTAGE",
                "sku":
                    "SKU-001",
                "status":
                    "FAILED",
                "execution":
                    "COORDINATED",
                "governance_enabled":
                    True,
                "governance_required":
                    True,
                "governance_checked":
                    True,
                "governance_violation":
                    False,
                "approval":
                    "HUMAN_APPROVAL_REQUIRED",
                "failure_condition":
                    True,
                "recovered":
                    False,
            },
        ]
    )


def test_prepare_analysis_data_marks_recovery_as_completion():

    dataframe = (
        prepare_analysis_data(
            _sample_dataframe()
        )
    )

    full = dataframe[
        dataframe[
            "configuration"
        ]
        == "FULL_SYSTEM"
    ].iloc[0]

    assert (
        full[
            "operational_completion"
        ]
        == 1.0
    )

    assert (
        full["recovery"]
        == 1.0
    )


def test_paired_dataset_matches_same_sku_and_scenario():

    dataframe = (
        prepare_analysis_data(
            _sample_dataframe()
        )
    )

    paired = (
        build_paired_dataset(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric=(
                "operational_completion"
            ),
        )
    )

    assert len(paired) == 1

    assert (
        paired.iloc[0][
            "full_system_value"
        ]
        == 1.0
    )

    assert (
        paired.iloc[0][
            "ablated_value"
        ]
        == 0.0
    )

    assert (
        paired.iloc[0][
            "architecture_advantage"
        ]
        == 1.0
    )


def test_lower_failure_rate_counts_as_architecture_advantage():

    dataframe = (
        prepare_analysis_data(
            _sample_dataframe()
        )
    )

    paired = (
        build_paired_dataset(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric=(
                "unrecovered_failure"
            ),
        )
    )

    assert (
        paired.iloc[0][
            "full_system_value"
        ]
        == 0.0
    )

    assert (
        paired.iloc[0][
            "ablated_value"
        ]
        == 1.0
    )

    assert (
        paired.iloc[0][
            "architecture_advantage"
        ]
        == 1.0
    )


def test_cluster_bootstrap_is_reproducible():

    dataframe = pd.DataFrame(
        {
            "sku": [
                "A",
                "B",
                "C",
            ],
            "difference": [
                1.0,
                0.0,
                1.0,
            ],
        }
    )

    first = (
        clustered_paired_bootstrap(
            dataframe,
            difference_column=(
                "difference"
            ),
            n_bootstrap=100,
            random_seed=42,
        )
    )

    second = (
        clustered_paired_bootstrap(
            dataframe,
            difference_column=(
                "difference"
            ),
            n_bootstrap=100,
            random_seed=42,
        )
    )

    assert (
        first.estimate
        == second.estimate
    )

    assert (
        first.lower
        == second.lower
    )

    assert (
        first.upper
        == second.upper
    )


def test_cluster_bootstrap_rejects_invalid_confidence_level():

    dataframe = pd.DataFrame(
        {
            "sku": ["A"],
            "difference": [1.0],
        }
    )

    with pytest.raises(
        ValueError
    ):

        clustered_paired_bootstrap(
            dataframe,
            difference_column=(
                "difference"
            ),
            confidence_level=1.5,
        )