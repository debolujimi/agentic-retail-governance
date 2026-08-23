from __future__ import annotations

import pandas as pd

from experiments.metrics.operational_metrics import (
    calculate_operational_metrics,
)


def test_recovered_operation_counts_as_completed():

    dataframe = pd.DataFrame(
        [
            {
                "configuration": "FULL_SYSTEM",
                "scenario": "SEVERE_SHORTAGE",
                "sku": "SKU-001",
                "forecast": 100.0,
                "reorder_point": 110.0,
                "order_required": True,
                "quantity": 70.0,
                "governance_enabled": True,
                "governance_required": True,
                "governance_checked": True,
                "governance_violation": False,
                "approval_required": True,
                "approval": "HUMAN_APPROVAL_REQUIRED",
                "execution": "COORDINATED",
                "failure_condition": True,
                "status": "RECOVERED",
                "recovered": True,
            }
        ]
    )

    metrics = calculate_operational_metrics(
        dataframe
    )

    row = metrics.iloc[0]

    assert row["successful_operations"] == 0
    assert row["recovered_operations"] == 1
    assert row["completed_operations"] == 1

    assert row["nominal_success_rate"] == 0.0
    assert row["operational_completion_rate"] == 100.0
    assert row["failure_rate"] == 0.0


def test_failed_operation_is_not_completed():

    dataframe = pd.DataFrame(
        [
            {
                "configuration": "NO_RESILIENCE",
                "scenario": "SEVERE_SHORTAGE",
                "sku": "SKU-001",
                "forecast": 100.0,
                "reorder_point": 110.0,
                "order_required": True,
                "quantity": 70.0,
                "governance_enabled": True,
                "governance_required": True,
                "governance_checked": True,
                "governance_violation": False,
                "approval_required": True,
                "approval": "HUMAN_APPROVAL_REQUIRED",
                "execution": "COORDINATED",
                "failure_condition": True,
                "status": "FAILED",
                "recovered": False,
            }
        ]
    )

    metrics = calculate_operational_metrics(
        dataframe
    )

    row = metrics.iloc[0]

    assert row["completed_operations"] == 0
    assert row["operational_completion_rate"] == 0.0
    assert row["failure_rate"] == 100.0


def test_success_and_recovery_are_both_operational_completions():

    dataframe = pd.DataFrame(
        [
            {
                "configuration": "FULL_SYSTEM",
                "scenario": "NORMAL_DEMAND",
                "sku": "SKU-001",
                "forecast": 20.0,
                "reorder_point": 30.0,
                "order_required": False,
                "quantity": 0.0,
                "governance_enabled": True,
                "governance_required": False,
                "governance_checked": True,
                "governance_violation": False,
                "approval_required": False,
                "approval": "AUTO_APPROVED",
                "execution": "COORDINATED",
                "failure_condition": False,
                "status": "SUCCESS",
                "recovered": False,
            },
            {
                "configuration": "FULL_SYSTEM",
                "scenario": "SEVERE_SHORTAGE",
                "sku": "SKU-002",
                "forecast": 100.0,
                "reorder_point": 110.0,
                "order_required": True,
                "quantity": 80.0,
                "governance_enabled": True,
                "governance_required": True,
                "governance_checked": True,
                "governance_violation": False,
                "approval_required": True,
                "approval": "HUMAN_APPROVAL_REQUIRED",
                "execution": "COORDINATED",
                "failure_condition": True,
                "status": "RECOVERED",
                "recovered": True,
            },
        ]
    )

    metrics = calculate_operational_metrics(
        dataframe
    )

    row = metrics.iloc[0]

    assert row["successful_operations"] == 1
    assert row["recovered_operations"] == 1
    assert row["completed_operations"] == 2

    assert row["nominal_success_rate"] == 50.0
    assert row["operational_completion_rate"] == 100.0
    assert row["failure_rate"] == 0.0