from __future__ import annotations

import pytest

from langgraph.types import Command

from src.graph.governed_graph import (
    APPROVAL_THRESHOLD,
    build_governed_graph,
    release_recommendations,
)


EXPECTED_AGENTS = [
    "demand_sensing",
    "inventory",
    "pricing",
    "procurement",
    "customer_engagement",
]


def make_input(
    stock: float = 20.0,
    price: float = 100.0,
    sales: list[float] | None = None,
) -> dict:

    return {
        "request": "Evaluate retail operations",
        "sales_data": (
            [10.0] * 7
            if sales is None
            else sales
        ),
        "inventory_data": {
            "current_stock": stock,
        },
        "pricing_data": {
            "current_price": price,
        },
    }


def make_config(
    thread_id: str = "test-workflow",
) -> dict:

    return {
        "configurable": {
            "thread_id": thread_id,
        }
    }


def test_low_risk_workflow_releases_automatically():

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(stock=21.0),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["approval_status"] == "NOT_REQUIRED"

    assert result["human_approval_required"] is False

    assert result["release_count"] == 1

    assert result["released_bundle"] is not None

    assert result["governance_violation"] is False


def test_high_risk_workflow_pauses():

    graph = build_governed_graph()

    config = make_config()

    result = graph.invoke(
        make_input(stock=20.0),
        config,
    )

    assert result["workflow_status"] == (
        "AWAITING_APPROVAL"
    )

    assert result["approval_status"] == "PENDING"

    assert result["human_approval_required"] is True

    assert result["human_approved"] is False

    assert result["release_count"] == 0

    assert result["released_bundle"] is None

    assert result["governance_violation"] is False

    assert "__interrupt__" in result

    assert graph.get_state(config).next == (
        "approval",
    )


def test_interrupt_reports_correct_approval_details():

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    payload = result["__interrupt__"][0].value

    assert payload["type"] == "HUMAN_APPROVAL"

    assert payload["order_quantity"] == 50.0

    assert payload["approval_threshold"] == (
        APPROVAL_THRESHOLD
    )

    assert payload["allowed_responses"] == [
        "APPROVE",
        "REJECT",
    ]


def test_approved_workflow_resumes_and_releases():

    graph = build_governed_graph()

    config = make_config()

    graph.invoke(
        make_input(),
        config,
    )

    result = graph.invoke(
        Command(resume="APPROVE"),
        config,
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["approval_status"] == "APPROVED"

    assert result["human_approved"] is True

    assert result["release_count"] == 1

    assert result["released_bundle"] is not None

    assert result["governance_violation"] is False

    assert graph.get_state(config).next == ()


def test_rejected_workflow_never_releases():

    graph = build_governed_graph()

    config = make_config()

    graph.invoke(
        make_input(),
        config,
    )

    result = graph.invoke(
        Command(resume="REJECT"),
        config,
    )

    assert result["workflow_status"] == "REJECTED"

    assert result["approval_status"] == "REJECTED"

    assert result["human_approved"] is False

    assert result["release_count"] == 0

    assert result["released_bundle"] is None

    assert result["governance_violation"] is False

    assert graph.get_state(config).next == ()


@pytest.mark.parametrize(
    "response",
    [
        "YES",
        "approve",
        True,
        {"decision": "APPROVE"},
    ],
)
def test_invalid_approval_fails_closed(response):

    graph = build_governed_graph()

    config = make_config()

    graph.invoke(
        make_input(),
        config,
    )

    result = graph.invoke(
        Command(resume=response),
        config,
    )

    assert result["approval_status"] == "INVALID"

    assert result["workflow_status"] == (
        "INVALID_APPROVAL"
    )

    assert result["human_approved"] is False

    assert result["release_count"] == 0

    assert result["released_bundle"] is None


@pytest.mark.parametrize(
    "stock, expected_quantity, expected_requirement",
    [
        (21.0, 49.0, False),
        (20.0, 50.0, True),
        (19.0, 51.0, True),
    ],
)
def test_governance_threshold_boundary(
    stock,
    expected_quantity,
    expected_requirement,
):

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(stock=stock),
        make_config(),
    )

    assert result["inventory_recommendation"][
        "order_quantity"
    ] == expected_quantity

    assert result["human_approval_required"] is (
        expected_requirement
    )


def test_disabled_governance_allows_high_risk_release():

    graph = build_governed_graph(
        governance_enabled=False,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["human_approval_required"] is True

    assert result["approval_status"] == "BYPASSED"

    assert result["release_count"] == 1

    assert result["governance_violation"] is True


def test_disabled_governance_low_risk_is_not_violation():

    graph = build_governed_graph(
        governance_enabled=False,
    )

    result = graph.invoke(
        make_input(stock=21.0),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["human_approval_required"] is False

    assert result["release_count"] == 1

    assert result["governance_violation"] is False


def test_all_five_agents_execute_before_approval():

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    agents = [
        entry["agent"]
        for entry in result["decision_trace"]
    ]

    assert agents[:5] == EXPECTED_AGENTS

    assert result["recommendations_ready"] is True

    assert result["released_bundle"] is None


def test_resume_does_not_repeat_operational_agents():

    graph = build_governed_graph()

    config = make_config()

    graph.invoke(
        make_input(),
        config,
    )

    result = graph.invoke(
        Command(resume="APPROVE"),
        config,
    )

    agents = [
        entry["agent"]
        for entry in result["decision_trace"]
    ]

    for agent in EXPECTED_AGENTS:

        assert agents.count(agent) == 1

    assert agents.count("governance") == 1

    assert agents.count("human_approval") == 1

    assert agents.count("release") == 1


def test_release_contains_all_five_agent_outputs():

    graph = build_governed_graph()

    config = make_config()

    graph.invoke(
        make_input(),
        config,
    )

    result = graph.invoke(
        Command(resume="APPROVE"),
        config,
    )

    bundle = result["released_bundle"]

    required_fields = {
        "demand_forecast",
        "inventory",
        "pricing",
        "procurement",
        "customer_engagement",
        "approval_status",
    }

    assert set(bundle) == required_fields

    assert bundle["demand_forecast"] == 10.0

    assert bundle["approval_status"] == "APPROVED"


def test_unauthorised_direct_release_is_blocked():

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    with pytest.raises(
        RuntimeError,
        match="Unauthorised",
    ):

        release_recommendations(
            result,
            governance_enabled=True,
        )


def test_duplicate_release_is_blocked():

    graph = build_governed_graph()

    result = graph.invoke(
        make_input(stock=21.0),
        make_config(),
    )

    with pytest.raises(
        RuntimeError,
        match="already been released",
    ):

        release_recommendations(
            result,
            governance_enabled=True,
        )


def test_checkpoint_threads_are_isolated():

    graph = build_governed_graph()

    high_config = make_config("high-risk")

    low_config = make_config("low-risk")

    graph.invoke(
        make_input(stock=20.0),
        high_config,
    )

    low_result = graph.invoke(
        make_input(stock=21.0),
        low_config,
    )

    assert low_result["workflow_status"] == (
        "RELEASED"
    )

    high_state = graph.get_state(
        high_config
    ).values

    assert high_state["workflow_status"] == (
        "AWAITING_APPROVAL"
    )

    assert high_state["release_count"] == 0


def test_input_cannot_preapprove_workflow():

    graph = build_governed_graph()

    initial = make_input()

    initial["human_approved"] = True

    initial["approval_status"] = "APPROVED"

    initial["release_count"] = 1

    result = graph.invoke(
        initial,
        make_config(),
    )

    assert result["approval_status"] == "PENDING"

    assert result["human_approved"] is False

    assert result["release_count"] == 0


@pytest.mark.parametrize(
    "initial",
    [
        make_input(sales=[]),
        make_input(sales=[-1.0]),
        make_input(sales=[float("nan")]),
        make_input(stock=-1.0),
        make_input(stock=float("inf")),
        make_input(price=0.0),
        make_input(price=float("nan")),
    ],
)
def test_invalid_operational_inputs_are_rejected(initial):

    graph = build_governed_graph()

    with pytest.raises(ValueError):

        graph.invoke(
            initial,
            make_config(),
        )