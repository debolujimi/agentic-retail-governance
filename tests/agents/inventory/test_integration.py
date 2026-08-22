from __future__ import annotations

import pandas as pd

from src.agents.inventory.agent import InventoryAgent
from src.agents.inventory.forecaster import InventoryForecastAdapter
from src.agents.inventory.models import InventoryDecision
from src.forecasting.baseline import BaselineForecaster
from src.forecasting.service import ForecastingService


def sample_data() -> pd.DataFrame:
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

    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    return adapter


def test_forecasting_to_inventory_snapshot():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert snapshot.sku == "SKU-001"
    assert snapshot.forecast_demand > 0
    assert snapshot.current_stock == 20.0


def test_inventory_snapshot_to_agent_decision():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    agent = InventoryAgent()

    decision = agent.run(snapshot)

    assert isinstance(
        decision,
        InventoryDecision,
    )

    assert decision.sku == "SKU-001"
    assert decision.decision == "ORDER"
    assert decision.urgency == "HIGH"


def test_complete_forecasting_to_inventory_pipeline():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    agent = InventoryAgent()

    decision = agent.run(snapshot)

    assert decision.sku == snapshot.sku
    assert decision.decision == "ORDER"
    assert decision.recommended_quantity > 0
    assert decision.urgency == "HIGH"
    assert decision.rationale


def test_complete_pipeline_can_produce_monitor_decision():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-002",
        current_stock=35.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    agent = InventoryAgent()

    decision = agent.run(snapshot)

    assert decision.sku == "SKU-002"
    assert decision.decision == "MONITOR"
    assert decision.urgency == "MEDIUM"
    assert decision.recommended_quantity == 0.0


def test_complete_pipeline_can_produce_no_action():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-003",
        current_stock=100.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    agent = InventoryAgent()

    decision = agent.run(snapshot)

    assert decision.sku == "SKU-003"
    assert decision.decision == "NO_ACTION"
    assert decision.urgency == "LOW"
    assert decision.recommended_quantity == 0.0


def test_pipeline_preserves_sku_identity():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    snapshot = adapter.build_snapshot(
        df=sample_data(),
        sku="RETAIL-ABC-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision = InventoryAgent().run(snapshot)

    assert snapshot.sku == "RETAIL-ABC-001"
    assert decision.sku == "RETAIL-ABC-001"


def test_pipeline_is_deterministic():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    agent = InventoryAgent()

    snapshot_1 = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    snapshot_2 = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    decision_1 = agent.run(snapshot_1)
    decision_2 = agent.run(snapshot_2)

    assert snapshot_1 == snapshot_2
    assert decision_1 == decision_2