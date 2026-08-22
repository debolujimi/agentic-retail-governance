from __future__ import annotations

import pandas as pd
import pytest

from src.agents.inventory.actions import (
    InventoryAction,
    InventoryActionService,
)
from src.agents.inventory.agent import InventoryAgent
from src.agents.inventory.forecaster import InventoryForecastAdapter
from src.agents.inventory.models import (
    InventoryDecision,
    InventorySnapshot,
)
from src.forecasting.baseline import BaselineForecaster
from src.forecasting.service import ForecastingService


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------


def sample_sales_data() -> pd.DataFrame:
    """
    Create deterministic historical retail sales data for workflow tests.
    """

    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2026-01-01",
                periods=14,
                freq="D",
            ),
            "sales": [
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                34,
                36,
            ],
        }
    )


# ---------------------------------------------------------------------------
# Component factories
# ---------------------------------------------------------------------------


def create_forecasting_service() -> ForecastingService:
    """
    Create the deterministic forecasting service used by the workflow.
    """

    return ForecastingService(
        model=BaselineForecaster(),
    )


def create_forecast_adapter() -> InventoryForecastAdapter:
    """
    Create the inventory forecasting adapter.
    """

    return InventoryForecastAdapter(
        forecasting_service=create_forecasting_service(),
    )


def create_inventory_agent() -> InventoryAgent:
    """
    Create the inventory decision agent.
    """

    return InventoryAgent()


def create_action_service() -> InventoryActionService:
    """
    Create the inventory action service.
    """

    return InventoryActionService()


# ---------------------------------------------------------------------------
# Forecasting -> Inventory workflow
# ---------------------------------------------------------------------------


def test_forecasting_builds_inventory_snapshot():
    """
    Verify that the forecasting layer produces an InventorySnapshot.
    """

    adapter = create_forecast_adapter()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert isinstance(
        snapshot,
        InventorySnapshot,
    )

    assert snapshot.sku == "SKU-001"
    assert snapshot.current_stock == 20.0
    assert snapshot.lead_time_days == 5
    assert snapshot.safety_stock == 10.0
    assert snapshot.reorder_point == 30.0

    assert snapshot.forecast_demand > 0


def test_inventory_snapshot_is_consumed_by_inventory_agent():
    """
    Verify that an InventorySnapshot produced by forecasting can be
    passed directly into the InventoryAgent.
    """

    adapter = create_forecast_adapter()
    agent = create_inventory_agent()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = agent.run(snapshot)

    assert isinstance(
        decision,
        InventoryDecision,
    )

    assert decision.sku == snapshot.sku


# ---------------------------------------------------------------------------
# Inventory decision -> operational action workflow
# ---------------------------------------------------------------------------


def test_inventory_decision_creates_operational_action():
    """
    Verify that the inventory agent's decision is converted into an
    operational action.
    """

    adapter = create_forecast_adapter()
    agent = create_inventory_agent()
    action_service = create_action_service()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = agent.run(snapshot)
    action = action_service.create_action(decision)

    assert isinstance(
        action,
        InventoryAction,
    )

    assert action.sku == decision.sku
    assert action.urgency == decision.urgency
    assert action.rationale


def test_order_decision_produces_replenishment_request():
    """
    Verify the complete low-stock path:

        Forecast
            -> InventorySnapshot
            -> InventoryAgent
            -> ORDER
            -> CREATE_REPLENISHMENT_REQUEST
            -> PENDING_APPROVAL
    """

    adapter = create_forecast_adapter()
    agent = create_inventory_agent()
    action_service = create_action_service()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = agent.run(snapshot)

    assert decision.decision == "ORDER"

    action = action_service.create_action(
        decision
    )

    assert action.action == (
        "CREATE_REPLENISHMENT_REQUEST"
    )

    assert action.status == "PENDING_APPROVAL"

    assert action.quantity == (
        decision.recommended_quantity
    )


# ---------------------------------------------------------------------------
# Full end-to-end workflow
# ---------------------------------------------------------------------------


def test_complete_inventory_workflow():
    """
    Execute the complete deterministic inventory workflow.

    Workflow:

        Historical sales
                |
                v
        ForecastingService
                |
                v
        InventoryForecastAdapter
                |
                v
        InventorySnapshot
                |
                v
        InventoryAgent
                |
                v
        InventoryDecision
                |
                v
        InventoryActionService
                |
                v
        InventoryAction
    """

    sales_data = sample_sales_data()

    forecasting_service = create_forecasting_service()

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    agent = create_inventory_agent()

    action_service = create_action_service()

    # ---------------------------------------------------------------
    # Step 1: Forecast demand
    # ---------------------------------------------------------------

    forecast_result = forecasting_service.forecast(
        df=sales_data,
        horizon=3,
    )

    assert len(
        forecast_result.predictions
    ) == 3

    assert (
        forecast_result.predictions.sum()
        > 0
    )

    # ---------------------------------------------------------------
    # Step 2: Build inventory state
    # ---------------------------------------------------------------

    snapshot = adapter.build_snapshot(
        df=sales_data,
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert isinstance(
        snapshot,
        InventorySnapshot,
    )

    assert snapshot.forecast_demand == pytest.approx(
        float(
            forecast_result.predictions.sum()
        )
    )

    # ---------------------------------------------------------------
    # Step 3: Make inventory decision
    # ---------------------------------------------------------------

    decision = agent.run(
        snapshot
    )

    assert isinstance(
        decision,
        InventoryDecision,
    )

    assert decision.sku == "SKU-001"

    # ---------------------------------------------------------------
    # Step 4: Convert decision into operational action
    # ---------------------------------------------------------------

    action = action_service.create_action(
        decision
    )

    assert isinstance(
        action,
        InventoryAction,
    )

    assert action.sku == decision.sku
    assert action.urgency == decision.urgency
    assert action.rationale


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_complete_workflow_is_deterministic():
    """
    Verify that identical inputs produce identical workflow outputs.
    """

    sales_data = sample_sales_data()

    def run_workflow() -> tuple[
        InventorySnapshot,
        InventoryDecision,
        InventoryAction,
    ]:
        adapter = create_forecast_adapter()
        agent = create_inventory_agent()
        action_service = create_action_service()

        snapshot = adapter.build_snapshot(
            df=sales_data,
            sku="SKU-001",
            current_stock=20.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
            horizon=3,
        )

        decision = agent.run(
            snapshot
        )

        action = action_service.create_action(
            decision
        )

        return (
            snapshot,
            decision,
            action,
        )

    first_snapshot, first_decision, first_action = (
        run_workflow()
    )

    second_snapshot, second_decision, second_action = (
        run_workflow()
    )

    assert first_snapshot == second_snapshot
    assert first_decision == second_decision
    assert first_action == second_action


# ---------------------------------------------------------------------------
# Workflow safety and validation
# ---------------------------------------------------------------------------


def test_workflow_does_not_execute_external_side_effects():
    """
    Verify that the current action layer only creates a structured
    action representation and does not execute procurement operations.
    """

    adapter = create_forecast_adapter()
    agent = create_inventory_agent()
    action_service = create_action_service()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = agent.run(
        snapshot
    )

    action = action_service.create_action(
        decision
    )

    assert isinstance(
        action,
        InventoryAction,
    )

    # The action is represented as a pending operational request.
    # No external procurement system is called at this stage.
    if decision.decision == "ORDER":
        assert action.action == (
            "CREATE_REPLENISHMENT_REQUEST"
        )
        assert action.status == "PENDING_APPROVAL"


def test_workflow_preserves_sku_identity():
    """
    Verify that the SKU identity is preserved throughout the complete
    workflow.
    """

    adapter = create_forecast_adapter()
    agent = create_inventory_agent()
    action_service = create_action_service()

    snapshot = adapter.build_snapshot(
        df=sample_sales_data(),
        sku="SKU-TEST-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = agent.run(
        snapshot
    )

    action = action_service.create_action(
        decision
    )

    assert snapshot.sku == "SKU-TEST-001"
    assert decision.sku == "SKU-TEST-001"
    assert action.sku == "SKU-TEST-001"

