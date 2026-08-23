from __future__ import annotations

import pytest

from experiments.multi_agent.pricing_agent import (
    PricingAction,
    PricingAgent,
    PricingPolicyConfig,
)


def test_pricing_agent_increases_price_under_demand_pressure():
    agent = PricingAgent()

    result = agent.decide(
        current_price=100.0,
        forecast_demand=100.0,
        current_stock=50.0,
    )

    assert result.agent == "pricing"
    assert result.action == PricingAction.INCREASE_PRICE
    assert result.current_price == 100.0
    assert result.recommended_price == 105.0
    assert result.price_change == 5.0
    assert result.price_change_pct == 5.0
    assert "high relative" in result.rationale.lower()


def test_pricing_agent_reduces_price_for_excess_stock():
    agent = PricingAgent()

    result = agent.decide(
        current_price=100.0,
        forecast_demand=20.0,
        current_stock=150.0,
    )

    assert result.action == PricingAction.REDUCE_PRICE
    assert result.recommended_price == 95.0
    assert result.price_change == -5.0
    assert result.price_change_pct == -5.0
    assert "inventory is high" in result.rationale.lower()


def test_pricing_agent_keeps_price_when_conditions_are_balanced():
    agent = PricingAgent()

    result = agent.decide(
        current_price=100.0,
        forecast_demand=50.0,
        current_stock=75.0,
    )

    assert result.action == PricingAction.KEEP_PRICE
    assert result.recommended_price == 100.0
    assert result.price_change == 0.0
    assert result.price_change_pct == 0.0


def test_pricing_agent_handles_zero_forecast():
    agent = PricingAgent()

    result = agent.decide(
        current_price=100.0,
        forecast_demand=0.0,
        current_stock=100.0,
    )

    assert result.action == PricingAction.KEEP_PRICE
    assert result.recommended_price == 100.0


def test_custom_price_increase_rate():
    config = PricingPolicyConfig(
        increase_rate=0.10,
    )

    agent = PricingAgent(config=config)

    result = agent.decide(
        current_price=100.0,
        forecast_demand=100.0,
        current_stock=50.0,
    )

    assert result.action == PricingAction.INCREASE_PRICE
    assert result.recommended_price == 110.0
    assert result.price_change_pct == 10.0


def test_custom_price_reduction_rate():
    config = PricingPolicyConfig(
        reduction_rate=0.10,
    )

    agent = PricingAgent(config=config)

    result = agent.decide(
        current_price=100.0,
        forecast_demand=20.0,
        current_stock=150.0,
    )

    assert result.action == PricingAction.REDUCE_PRICE
    assert result.recommended_price == 90.0
    assert result.price_change_pct == -10.0


@pytest.mark.parametrize(
    "current_price",
    [
        0.0,
        -1.0,
        -100.0,
    ],
)
def test_pricing_agent_rejects_non_positive_price(
    current_price: float,
):
    agent = PricingAgent()

    with pytest.raises(
        ValueError,
        match="current_price must be positive",
    ):
        agent.decide(
            current_price=current_price,
            forecast_demand=50.0,
            current_stock=50.0,
        )


def test_pricing_agent_rejects_negative_forecast():
    agent = PricingAgent()

    with pytest.raises(
        ValueError,
        match="forecast_demand cannot be negative",
    ):
        agent.decide(
            current_price=100.0,
            forecast_demand=-1.0,
            current_stock=50.0,
        )


def test_pricing_agent_rejects_negative_stock():
    agent = PricingAgent()

    with pytest.raises(
        ValueError,
        match="current_stock cannot be negative",
    ):
        agent.decide(
            current_price=100.0,
            forecast_demand=50.0,
            current_stock=-1.0,
        )


@pytest.mark.parametrize(
    "config",
    [
        PricingPolicyConfig(
            demand_pressure_threshold=0.0,
        ),
        PricingPolicyConfig(
            excess_stock_threshold=0.0,
        ),
        PricingPolicyConfig(
            increase_rate=-0.01,
        ),
        PricingPolicyConfig(
            increase_rate=1.0,
        ),
        PricingPolicyConfig(
            reduction_rate=-0.01,
        ),
        PricingPolicyConfig(
            reduction_rate=1.0,
        ),
    ],
)
def test_invalid_pricing_policy_is_rejected(
    config: PricingPolicyConfig,
):
    with pytest.raises(ValueError):
        PricingAgent(config=config)