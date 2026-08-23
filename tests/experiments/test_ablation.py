from __future__ import annotations

from experiments.ablation.run_ablation import (
    GOVERNANCE_THRESHOLD,
    run_configuration,
)


def test_inventory_decision_is_triggered_when_stock_is_below_reorder_point():
    result = run_configuration(
        demand=[100.0, 100.0, 100.0],
        current_stock=50.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    assert result["forecast"] == 100.0
    assert result["reorder_point"] == 110.0
    assert result["order_required"] is True
    assert result["quantity"] == 60.0


def test_no_order_is_required_when_stock_exceeds_reorder_point():
    result = run_configuration(
        demand=[100.0, 100.0, 100.0],
        current_stock=150.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    assert result["order_required"] is False
    assert result["quantity"] == 0.0


def test_coordination_changes_execution_mode():
    coordinated = run_configuration(
        demand=[100.0],
        current_stock=50.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    direct = run_configuration(
        demand=[100.0],
        current_stock=50.0,
        coordination=False,
        governance=True,
        resilience=True,
    )

    assert coordinated["execution"] == "COORDINATED"
    assert direct["execution"] == "DIRECT"


def test_governance_requires_human_approval_above_threshold():
    result = run_configuration(
        demand=[100.0],
        current_stock=0.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    assert result["quantity"] == 110.0
    assert result["approval_required"] is True
    assert result["approval"] == "HUMAN_APPROVAL_REQUIRED"


def test_governance_auto_approves_below_threshold():
    result = run_configuration(
        demand=[50.0],
        current_stock=20.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    assert result["quantity"] == 40.0
    assert result["quantity"] < GOVERNANCE_THRESHOLD
    assert result["approval_required"] is False
    assert result["approval"] == "AUTO_APPROVED"


def test_no_governance_disables_human_approval_gate():
    result = run_configuration(
        demand=[100.0],
        current_stock=0.0,
        coordination=True,
        governance=False,
        resilience=True,
    )

    assert result["quantity"] == 110.0

    assert result["governance_enabled"] is False
    assert result["governance_required"] is True
    assert result["governance_checked"] is False
    assert result["governance_violation"] is True

    assert result["approval_required"] is False
    assert result["approval"] == "GOVERNANCE_BYPASSED"


def test_resilience_recovers_from_failure():
    result = run_configuration(
        demand=[100.0],
        current_stock=0.0,
        coordination=True,
        governance=True,
        resilience=True,
        failure_condition=True,
    )

    assert result["failure_condition"] is True
    assert result["status"] == "RECOVERED"
    assert result["recovered"] is True


def test_no_resilience_fails_under_failure_condition():
    result = run_configuration(
        demand=[100.0],
        current_stock=0.0,
        coordination=True,
        governance=True,
        resilience=False,
        failure_condition=True,
    )

    assert result["failure_condition"] is True
    assert result["status"] == "FAILED"
    assert result["recovered"] is False


def test_success_without_failure_does_not_count_as_recovery():
    result = run_configuration(
        demand=[100.0],
        current_stock=0.0,
        coordination=True,
        governance=True,
        resilience=True,
        failure_condition=False,
    )

    assert result["status"] == "SUCCESS"
    assert result["recovered"] is False


def test_resilience_does_not_change_inventory_quantity():
    resilient = run_configuration(
        demand=[100.0],
        current_stock=50.0,
        coordination=True,
        governance=True,
        resilience=True,
    )

    non_resilient = run_configuration(
        demand=[100.0],
        current_stock=50.0,
        coordination=True,
        governance=True,
        resilience=False,
    )

    assert resilient["quantity"] == non_resilient["quantity"]


def test_empty_demand_is_rejected():
    try:
        run_configuration(
            demand=[],
            current_stock=100.0,
            coordination=True,
            governance=True,
            resilience=True,
        )
    except ValueError as error:
        assert "demand" in str(error)
    else:
        raise AssertionError(
            "Expected ValueError for empty demand."
        )