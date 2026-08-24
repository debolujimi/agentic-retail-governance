from __future__ import annotations

import pytest

from experiments.simulation.topology_resilience import (
    FailureStage,
    Topology,
    run_topology,
)


DEMAND = [
    40.0,
    45.0,
    50.0,
    55.0,
    60.0,
    65.0,
    70.0,
]


def test_no_failure_produces_equivalent_decisions():
    mas = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
    )

    single = run_topology(
        topology=Topology.SINGLE_AGENT,
        demand=DEMAND,
        current_stock=20.0,
    )

    assert mas.completed is True
    assert single.completed is True

    assert mas.forecast == single.forecast

    assert (
        mas.inventory_decision
        == single.inventory_decision
    )

    assert (
        mas.order_quantity
        == single.order_quantity
    )

    assert (
        mas.procurement_decision
        == single.procurement_decision
    )

    assert mas.stage_executions == 3
    assert single.stage_executions == 3


def test_demand_failure_has_no_topology_advantage():
    mas = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.DEMAND,
    )

    single = run_topology(
        topology=Topology.SINGLE_AGENT,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.DEMAND,
    )

    assert mas.completed is True
    assert single.completed is True

    assert mas.recovered is True
    assert single.recovered is True

    assert mas.stage_executions == 4
    assert single.stage_executions == 4

    assert mas.restart_scope == 3
    assert single.restart_scope == 3


def test_inventory_failure_isolated_by_three_agent_topology():
    mas = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.INVENTORY,
    )

    single = run_topology(
        topology=Topology.SINGLE_AGENT,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.INVENTORY,
    )

    assert mas.completed is True
    assert single.completed is True

    assert mas.recovered is True
    assert single.recovered is True

    assert mas.stage_executions == 4
    assert single.stage_executions == 5

    assert mas.restart_scope == 2
    assert single.restart_scope == 3

    assert (
        mas.stage_executions
        < single.stage_executions
    )


def test_procurement_failure_has_largest_topology_advantage():
    mas = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.PROCUREMENT,
    )

    single = run_topology(
        topology=Topology.SINGLE_AGENT,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.PROCUREMENT,
    )

    assert mas.completed is True
    assert single.completed is True

    assert mas.stage_executions == 4
    assert single.stage_executions == 6

    assert mas.restart_scope == 1
    assert single.restart_scope == 3

    assert (
        single.stage_executions
        - mas.stage_executions
    ) == 2


@pytest.mark.parametrize(
    "failure_stage",
    [
        FailureStage.DEMAND,
        FailureStage.INVENTORY,
        FailureStage.PROCUREMENT,
    ],
)
def test_recovery_preserves_final_operational_decisions(
    failure_stage: FailureStage,
):
    baseline = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.NONE,
    )

    mas = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=failure_stage,
    )

    single = run_topology(
        topology=Topology.SINGLE_AGENT,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=failure_stage,
    )

    assert mas.forecast == baseline.forecast
    assert single.forecast == baseline.forecast

    assert (
        mas.inventory_decision
        == baseline.inventory_decision
    )

    assert (
        single.inventory_decision
        == baseline.inventory_decision
    )

    assert (
        mas.order_quantity
        == baseline.order_quantity
    )

    assert (
        single.order_quantity
        == baseline.order_quantity
    )

    assert (
        mas.procurement_decision
        == baseline.procurement_decision
    )

    assert (
        single.procurement_decision
        == baseline.procurement_decision
    )


def test_failure_without_recovery_causes_incomplete_workflow():
    result = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.INVENTORY,
        recovery_enabled=False,
    )

    assert result.completed is False
    assert result.recovered is False
    assert result.failure_events == 1
    assert result.recovery_attempts == 0


def test_failure_is_injected_only_once():
    result = run_topology(
        topology=Topology.THREE_AGENT_CORE,
        demand=DEMAND,
        current_stock=20.0,
        failure_stage=FailureStage.PROCUREMENT,
    )

    assert result.failure_events == 1
    assert result.recovery_attempts == 1
    assert result.completed is True


def test_invalid_topology_is_rejected():
    with pytest.raises(
        ValueError,
        match="Unknown topology",
    ):
        run_topology(
            topology="INVALID",
            demand=DEMAND,
            current_stock=20.0,
        )


def test_invalid_failure_stage_is_rejected():
    with pytest.raises(
        ValueError,
        match="Unknown failure stage",
    ):
        run_topology(
            topology=Topology.THREE_AGENT_CORE,
            demand=DEMAND,
            current_stock=20.0,
            failure_stage="INVALID",
        )


def test_empty_demand_is_rejected():
    with pytest.raises(
        ValueError,
        match="demand must contain at least one observation",
    ):
        run_topology(
            topology=Topology.THREE_AGENT_CORE,
            demand=[],
            current_stock=20.0,
        )


def test_negative_stock_is_rejected():
    with pytest.raises(
        ValueError,
        match="current_stock cannot be negative",
    ):
        run_topology(
            topology=Topology.THREE_AGENT_CORE,
            demand=DEMAND,
            current_stock=-1.0,
        )