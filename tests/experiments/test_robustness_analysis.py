from __future__ import annotations

import pandas as pd
import pytest

from experiments.statistics.robustness_analysis import (
    analyse_robustness_contrast,
    build_matched_robustness_pairs,
    prepare_robustness_data,
    validate_robustness_structure,
)


def _matched_dataframe() -> pd.DataFrame:

    records = []

    configurations = [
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

    for replication in [
        1,
        2,
    ]:

        for configuration in configurations:

            failure_condition = True

            if configuration[
                "resilience"
            ]:

                status = "RECOVERED"
                recovered = True

            else:

                status = "FAILED"
                recovered = False

            governance_required = True

            if configuration[
                "governance"
            ]:

                governance_checked = True
                governance_violation = False

                approval = (
                    "HUMAN_APPROVAL_REQUIRED"
                )

            else:

                governance_checked = False
                governance_violation = True

                approval = (
                    "GOVERNANCE_BYPASSED"
                )

            execution = (
                "COORDINATED"
                if configuration[
                    "coordination"
                ]
                else "DIRECT"
            )

            records.append(
                {
                    "configuration":
                        configuration[
                            "name"
                        ],

                    "scenario":
                        "SEVERE_SHORTAGE",

                    "sku":
                        "SKU-001",

                    "replication":
                        replication,

                    "status":
                        status,

                    "execution":
                        execution,

                    "failure_condition":
                        failure_condition,

                    "recovered":
                        recovered,

                    "governance_enabled":
                        configuration[
                            "governance"
                        ],

                    "governance_required":
                        governance_required,

                    "governance_checked":
                        governance_checked,

                    "governance_violation":
                        governance_violation,

                    "approval":
                        approval,

                    "forecast":
                        100.0
                        + replication,

                    "stochastic_stock":
                        40.0
                        + replication,
                }
            )

    return pd.DataFrame(
        records
    )


def test_matched_structure_is_valid():

    dataframe = (
        _matched_dataframe()
    )

    validation = (
        validate_robustness_structure(
            dataframe
        )
    )

    assert (
        validation["valid"]
        is True
    )

    assert (
        validation[
            "matched_environments"
        ]
        == 2
    )


def test_validation_detects_incomplete_environment():

    dataframe = (
        _matched_dataframe()
        .iloc[:-1]
        .copy()
    )

    validation = (
        validate_robustness_structure(
            dataframe
        )
    )

    assert (
        validation["valid"]
        is False
    )

    assert (
        validation[
            "incomplete_matched_environments"
        ]
        == 1
    )


def test_prepare_data_marks_recovered_as_completed():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    full = (
        dataframe[
            dataframe[
                "configuration"
            ]
            == "FULL_SYSTEM"
        ]
        .iloc[0]
    )

    assert (
        full[
            "operational_completion"
        ]
        == 1.0
    )

    assert (
        full[
            "unrecovered_failure"
        ]
        == 0.0
    )

    assert (
        full[
            "recovery"
        ]
        == 1.0
    )


def test_no_resilience_has_completion_disadvantage():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    paired = (
        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric=(
                "operational_completion"
            ),
        )
    )

    assert len(paired) == 2

    assert (
        paired[
            "full_system_value"
        ]
        .eq(1.0)
        .all()
    )

    assert (
        paired[
            "ablated_value"
        ]
        .eq(0.0)
        .all()
    )

    assert (
        paired[
            "architecture_advantage"
        ]
        .eq(1.0)
        .all()
    )


def test_failure_metric_direction_favours_full_system():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    paired = (
        build_matched_robustness_pairs(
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
        paired[
            "full_system_value"
        ]
        .eq(0.0)
        .all()
    )

    assert (
        paired[
            "ablated_value"
        ]
        .eq(1.0)
        .all()
    )

    assert (
        paired[
            "architecture_advantage"
        ]
        .eq(1.0)
        .all()
    )


def test_no_governance_creates_governance_violation():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    paired = (
        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                "NO_GOVERNANCE"
            ),
            metric=(
                "governance_violation"
            ),
        )
    )

    assert (
        paired[
            "full_system_value"
        ]
        .eq(0.0)
        .all()
    )

    assert (
        paired[
            "ablated_value"
        ]
        .eq(1.0)
        .all()
    )

    assert (
        paired[
            "architecture_advantage"
        ]
        .eq(1.0)
        .all()
    )


def test_governance_compliance_uses_required_decisions():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    paired = (
        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                "NO_GOVERNANCE"
            ),
            metric=(
                "governance_compliance"
            ),
        )
    )

    assert len(paired) == 2

    assert (
        paired[
            "full_system_value"
        ]
        .eq(1.0)
        .all()
    )

    assert (
        paired[
            "ablated_value"
        ]
        .eq(0.0)
        .all()
    )


def test_recovery_analysis_uses_failure_conditions_only():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    paired = (
        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric="recovery",
        )
    )

    assert len(paired) == 2

    assert (
        paired[
            "architecture_advantage"
        ]
        .eq(1.0)
        .all()
    )


def test_contrast_returns_percentage_point_effect():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    result = (
        analyse_robustness_contrast(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric=(
                "operational_completion"
            ),
            scenario=(
                "SEVERE_SHORTAGE"
            ),
            n_bootstrap=100,
            random_seed=42,
        )
    )

    assert (
        result[
            "full_system_rate"
        ]
        == pytest.approx(
            100.0
        )
    )

    assert (
        result[
            "ablated_rate"
        ]
        == pytest.approx(
            0.0
        )
    )

    assert (
        result[
            "architecture_advantage_pp"
        ]
        == pytest.approx(
            100.0
        )
    )


def test_unknown_metric_is_rejected():

    dataframe = (
        prepare_robustness_data(
            _matched_dataframe()
        )
    )

    with pytest.raises(
        ValueError
    ):

        build_matched_robustness_pairs(
            dataframe,
            ablation_configuration=(
                "NO_RESILIENCE"
            ),
            metric=(
                "NOT_A_METRIC"
            ),
        )