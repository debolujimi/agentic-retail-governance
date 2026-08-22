from __future__ import annotations

import pandas as pd
import pytest

from src.agents.inventory.forecaster import (
    InventoryForecastAdapter,
)
from src.agents.inventory.models import InventorySnapshot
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


def create_adapter() -> InventoryForecastAdapter:
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    return InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )


def test_adapter_can_be_created():
    adapter = create_adapter()

    assert isinstance(
        adapter,
        InventoryForecastAdapter,
    )


def test_adapter_accepts_forecasting_service():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    assert adapter.forecasting_service is forecasting_service


def test_adapter_rejects_invalid_forecasting_service():
    with pytest.raises(
        TypeError,
        match="ForecastingService",
    ):
        InventoryForecastAdapter(
            forecasting_service=None,
        )


def test_adapter_returns_inventory_snapshot():
    adapter = create_adapter()

    result = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert isinstance(
        result,
        InventorySnapshot,
    )


def test_adapter_preserves_inventory_attributes():
    adapter = create_adapter()

    result = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert result.sku == "SKU-001"
    assert result.current_stock == 20.0
    assert result.lead_time_days == 5
    assert result.safety_stock == 10.0
    assert result.reorder_point == 30.0


def test_adapter_generates_positive_forecast_demand():
    adapter = create_adapter()

    result = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
    )

    assert result.forecast_demand > 0


def test_adapter_forecast_demand_matches_prediction_sum():
    forecasting_service = ForecastingService(
        model=BaselineForecaster(),
    )

    adapter = InventoryForecastAdapter(
        forecasting_service=forecasting_service,
    )

    forecast_result = forecasting_service.forecast(
        df=sample_data(),
        horizon=3,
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

    expected = float(
        forecast_result.predictions.sum()
    )

    assert snapshot.forecast_demand == expected


def test_adapter_accepts_custom_forecasting_methods():
    adapter = create_adapter()

    result = adapter.build_snapshot(
        df=sample_data(),
        sku="SKU-001",
        current_stock=20.0,
        lead_time_days=5,
        safety_stock=10.0,
        reorder_point=30.0,
        horizon=3,
        methods=[
            "naive",
            "moving_average",
        ],
    )

    assert isinstance(
        result,
        InventorySnapshot,
    )


def test_adapter_rejects_invalid_dataframe():
    adapter = create_adapter()

    with pytest.raises(
        TypeError,
        match="DataFrame",
    ):
        adapter.build_snapshot(
            df=None,
            sku="SKU-001",
            current_stock=20.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
            horizon=3,
        )


def test_adapter_rejects_empty_sku():
    adapter = create_adapter()

    with pytest.raises(
        ValueError,
        match="sku cannot be empty",
    ):
        adapter.build_snapshot(
            df=sample_data(),
            sku="",
            current_stock=20.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
            horizon=3,
        )


def test_adapter_rejects_invalid_horizon():
    adapter = create_adapter()

    with pytest.raises(
        ValueError,
        match="horizon must be greater than zero",
    ):
        adapter.build_snapshot(
            df=sample_data(),
            sku="SKU-001",
            current_stock=20.0,
            lead_time_days=5,
            safety_stock=10.0,
            reorder_point=30.0,
            horizon=0,
        )