from __future__ import annotations

import pytest

from src.graph.basic_graph import graph


def _run_graph(
    *,
    demand: list[float],
    current_stock: float,
    current_price: float = 100.0,
) -> dict:

    return graph.invoke(
        {
            "request": "Evaluate retail operations",
            "sales_data": demand,
            "inventory_data": {
                "current_stock": current_stock,
            },
            "pricing_data": {
                "current_price": current_price,
            },
            "decision_trace": [],
            "warnings": [],
            "errors": [],
        }
    )


def test_langgraph_executes_complete_five_agent_workflow():
    result = _run_graph(
        demand=[
            40.0,
            45.0,
            50.0,
            55.0,
            60.0,
            65.0,
            70.0,
        ],
        current_stock=20.0,
    )

    assert result["workflow_status"] == "COMPLETED"

    assert result["demand_forecast"] == 55.0

    assert (
        result["inventory_recommendation"]["decision"]
        == "ORDER"
    )

    assert (
        result["procurement_recommendation"]["decision"]
        == "PROCURE"
    )

    assert (
        result["pricing_recommendation"]["action"]
        == "INCREASE_PRICE"
    )

    assert (
        result["customer_recommendation"]["action"]
        == "BACK_IN_STOCK_ALERT"
    )


def test_langgraph_records_expected_agent_trace():
    result = _run_graph(
        demand=[50.0] * 7,
        current_stock=20.0,
    )

    agents = [
        item["agent"]
        for item in result["decision_trace"]
    ]

    assert agents == [
        "demand_sensing",
        "inventory",
        "pricing",
        "procurement",
        "customer_engagement",
        "governance",
    ]


def test_langgraph_governance_escalates_large_order():
    result = _run_graph(
        demand=[100.0] * 7,
        current_stock=10.0,
    )

    assert result["human_approval_required"] is True
    assert result["risk_level"] == "HIGH"

    governance = result["decision_trace"][-1]

    assert governance["agent"] == "governance"

    assert (
        governance["decision"]
        == "HUMAN_APPROVAL_REQUIRED"
    )


def test_langgraph_auto_approves_zero_order():
    result = _run_graph(
        demand=[20.0] * 7,
        current_stock=100.0,
    )

    assert (
        result["inventory_recommendation"]["decision"]
        == "HOLD"
    )

    assert (
        result["inventory_recommendation"]["order_quantity"]
        == 0.0
    )

    assert result["human_approval_required"] is False
    assert result["risk_level"] == "NORMAL"

    governance = result["decision_trace"][-1]

    assert governance["decision"] == "AUTO_APPROVED"


def test_langgraph_zero_stock_triggers_customer_substitute():
    result = _run_graph(
        demand=[50.0] * 7,
        current_stock=0.0,
    )

    assert (
        result["customer_recommendation"]["action"]
        == "RECOMMEND_SUBSTITUTE"
    )


def test_langgraph_excess_stock_triggers_price_reduction():
    result = _run_graph(
        demand=[20.0] * 7,
        current_stock=150.0,
    )

    pricing = result[
        "pricing_recommendation"
    ]

    assert pricing["action"] == "REDUCE_PRICE"
    assert pricing["recommended_price"] == 95.0


def test_langgraph_excess_stock_stops_replenishment():
    result = _run_graph(
        demand=[20.0] * 7,
        current_stock=150.0,
    )

    inventory = result[
        "inventory_recommendation"
    ]

    procurement = result[
        "procurement_recommendation"
    ]

    assert inventory["decision"] == "HOLD"
    assert inventory["order_quantity"] == 0.0

    assert procurement["decision"] == "NO_PROCUREMENT"


def test_langgraph_price_reduction_triggers_promotion():
    result = _run_graph(
        demand=[20.0] * 7,
        current_stock=150.0,
    )

    assert (
        result["pricing_recommendation"]["action"]
        == "REDUCE_PRICE"
    )

    assert (
        result["customer_recommendation"]["action"]
        == "PROMOTE_PRODUCT"
    )


def test_langgraph_sufficient_stock_keeps_price_stable():
    """
    Five days of inventory coverage is sufficient to avoid
    replenishment but remains below the six-day excess-stock
    pricing threshold.
    """

    result = _run_graph(
        demand=[20.0] * 7,
        current_stock=100.0,
    )

    assert (
        result["inventory_recommendation"]["decision"]
        == "HOLD"
    )

    assert (
        result["procurement_recommendation"]["decision"]
        == "NO_PROCUREMENT"
    )

    assert (
        result["pricing_recommendation"]["action"]
        == "KEEP_PRICE"
    )

    assert (
        result["customer_recommendation"]["action"]
        == "STANDARD_ENGAGEMENT"
    )


def test_langgraph_preserves_empty_warning_and_error_lists():
    result = _run_graph(
        demand=[50.0] * 7,
        current_stock=75.0,
    )

    assert result["warnings"] == []
    assert result["errors"] == []
    assert result["workflow_status"] == "COMPLETED"


def test_langgraph_rejects_empty_demand():
    with pytest.raises(
        ValueError,
        match="sales_data must contain demand observations",
    ):
        _run_graph(
            demand=[],
            current_stock=50.0,
        )


@pytest.mark.parametrize(
    "current_price",
    [0.0, -1.0],
)
def test_langgraph_rejects_invalid_price(
    current_price: float,
):
    with pytest.raises(
        ValueError,
        match="current_price must be positive",
    ):
        _run_graph(
            demand=[50.0] * 7,
            current_stock=50.0,
            current_price=current_price,
        )