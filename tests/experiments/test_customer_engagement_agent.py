from __future__ import annotations

import pytest

from experiments.multi_agent.customer_engagement_agent import (
    CustomerAction,
    CustomerEngagementAgent,
)


def test_recommend_substitute_when_product_unavailable():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="ORDER",
        order_quantity=50.0,
        pricing_action="INCREASE_PRICE",
        current_stock=0.0,
        forecast_demand=50.0,
    )

    assert result.agent == "customer_engagement"
    assert result.action == CustomerAction.RECOMMEND_SUBSTITUTE
    assert "alternative product" in result.message.lower()
    assert "unavailable" in result.rationale.lower()


def test_back_in_stock_alert_when_replenishment_started():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="ORDER",
        order_quantity=30.0,
        pricing_action="KEEP_PRICE",
        current_stock=20.0,
        forecast_demand=50.0,
    )

    assert result.action == CustomerAction.BACK_IN_STOCK_ALERT
    assert "notified" in result.message.lower()
    assert "replenishment" in result.rationale.lower()


def test_promote_product_when_price_reduced():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="HOLD",
        order_quantity=0.0,
        pricing_action="REDUCE_PRICE",
        current_stock=100.0,
        forecast_demand=20.0,
    )

    assert result.action == CustomerAction.PROMOTE_PRODUCT
    assert "promote" in result.message.lower()
    assert "pricing agent" in result.rationale.lower()


def test_standard_engagement_under_normal_conditions():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="HOLD",
        order_quantity=0.0,
        pricing_action="KEEP_PRICE",
        current_stock=70.0,
        forecast_demand=50.0,
    )

    assert result.action == CustomerAction.STANDARD_ENGAGEMENT
    assert "standard customer engagement" in result.message.lower()


def test_zero_demand_with_available_stock_is_standard():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="HOLD",
        order_quantity=0.0,
        pricing_action="KEEP_PRICE",
        current_stock=50.0,
        forecast_demand=0.0,
    )

    assert result.action == CustomerAction.STANDARD_ENGAGEMENT


def test_zero_stock_and_zero_demand_is_not_substitute():
    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="HOLD",
        order_quantity=0.0,
        pricing_action="KEEP_PRICE",
        current_stock=0.0,
        forecast_demand=0.0,
    )

    assert result.action == CustomerAction.STANDARD_ENGAGEMENT


@pytest.mark.parametrize(
    "order_quantity",
    [-0.01, -1.0, -100.0],
)
def test_negative_order_quantity_is_rejected(
    order_quantity: float,
):
    agent = CustomerEngagementAgent()

    with pytest.raises(
        ValueError,
        match="order_quantity cannot be negative",
    ):
        agent.decide(
            inventory_decision="ORDER",
            order_quantity=order_quantity,
            pricing_action="KEEP_PRICE",
            current_stock=20.0,
            forecast_demand=50.0,
        )


@pytest.mark.parametrize(
    "current_stock",
    [-0.01, -1.0, -100.0],
)
def test_negative_current_stock_is_rejected(
    current_stock: float,
):
    agent = CustomerEngagementAgent()

    with pytest.raises(
        ValueError,
        match="current_stock cannot be negative",
    ):
        agent.decide(
            inventory_decision="ORDER",
            order_quantity=20.0,
            pricing_action="KEEP_PRICE",
            current_stock=current_stock,
            forecast_demand=50.0,
        )


@pytest.mark.parametrize(
    "forecast_demand",
    [-0.01, -1.0, -100.0],
)
def test_negative_forecast_demand_is_rejected(
    forecast_demand: float,
):
    agent = CustomerEngagementAgent()

    with pytest.raises(
        ValueError,
        match="forecast_demand cannot be negative",
    ):
        agent.decide(
            inventory_decision="HOLD",
            order_quantity=0.0,
            pricing_action="KEEP_PRICE",
            current_stock=50.0,
            forecast_demand=forecast_demand,
        )


def test_substitute_has_priority_over_replenishment_and_pricing():
    """
    Complete stock unavailability should dominate the
    other engagement responses.
    """

    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="ORDER",
        order_quantity=50.0,
        pricing_action="REDUCE_PRICE",
        current_stock=0.0,
        forecast_demand=50.0,
    )

    assert result.action == CustomerAction.RECOMMEND_SUBSTITUTE


def test_replenishment_has_priority_over_promotion():
    """
    Active stock pressure requiring replenishment should
    dominate a simultaneous promotional pricing signal.
    """

    agent = CustomerEngagementAgent()

    result = agent.decide(
        inventory_decision="ORDER",
        order_quantity=30.0,
        pricing_action="REDUCE_PRICE",
        current_stock=20.0,
        forecast_demand=50.0,
    )

    assert result.action == CustomerAction.BACK_IN_STOCK_ALERT