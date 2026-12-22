from __future__ import annotations

import pytest

from langgraph.types import Command

import src.graph.resilient_graph as resilient

from src.graph.governed_graph import (
    build_governed_graph,
)

from src.graph.resilient_graph import (
    OPERATIONAL_STAGES,
    FailureSpecification,
    build_resilient_graph,
)


def make_input(
    stock: float = 21.0,
) -> dict:

    return {
        "request": "Evaluate resilience",

        "sales_data": [10.0] * 7,

        "inventory_data": {
            "current_stock": stock,
        },

        "pricing_data": {
            "current_price": 100.0,
        },
    }


def make_config(
    thread_id: str = "resilience-test",
) -> dict:

    return {
        "configurable": {
            "thread_id": thread_id,
        }
    }


def test_normal_workflow_requires_no_recovery():

    graph = build_resilient_graph()

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["recovery_status"] == (
        "NOT_REQUIRED"
    )

    assert result["failed_attempts"] == 0

    assert result["retry_attempts"] == 0

    assert sum(
        result["stage_attempts"].values()
    ) == 5

    assert sum(
        result["stage_successes"].values()
    ) == 5

    assert sum(
        result["stage_body_calls"].values()
    ) == 5

    assert result["release_count"] == 1


def test_normal_outputs_match_governed_graph():

    governed = build_governed_graph()

    enhanced = build_resilient_graph()

    original_result = governed.invoke(
        make_input(),
        make_config("original"),
    )

    enhanced_result = enhanced.invoke(
        make_input(),
        make_config("enhanced"),
    )

    assert enhanced_result["released_bundle"] == (
        original_result["released_bundle"]
    )


@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_transient_failure_recovers_at_every_stage(
    stage,
):

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage=stage,
            mode="TRANSIENT",
        ),
        max_retries=1,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["recovery_status"] == "RECOVERED"

    assert result["failed_attempts"] == 1

    assert result["retry_attempts"] == 1

    assert result["stage_attempts"][stage] == 2

    assert sum(
        result["stage_attempts"].values()
    ) == 6

    assert sum(
        result["stage_body_calls"].values()
    ) == 5

    for operational_stage in OPERATIONAL_STAGES:

        assert result["stage_successes"][
            operational_stage
        ] == 1

        if operational_stage != stage:

            assert result["stage_attempts"][
                operational_stage
            ] == 1

    assert result["release_count"] == 1

    assert result["errors"] == []

    assert result["governance_violation"] is False


@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_persistent_failure_blocks_release(
    stage,
):

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage=stage,
            mode="PERSISTENT",
        ),
        max_retries=1,
    )

    config = make_config()

    result = graph.invoke(
        make_input(),
        config,
    )

    assert result["workflow_status"] == (
        "FAILED_UNRECOVERED"
    )

    assert result["recovery_status"] == (
        "UNRECOVERED"
    )

    assert result["failed_attempts"] == 2

    assert result["retry_attempts"] == 1

    assert result["stage_attempts"][stage] == 2

    assert result["stage_successes"][stage] == 0

    assert result["stage_body_calls"][stage] == 0

    assert result["release_count"] == 0

    assert result["released_bundle"] is None

    assert result["recommendations_ready"] is False

    assert result["approval_status"] == "UNASSESSED"

    assert len(result["errors"]) == 1

    failed_index = OPERATIONAL_STAGES.index(
        stage
    )

    for upstream in OPERATIONAL_STAGES[
        :failed_index
    ]:

        assert result["stage_successes"][
            upstream
        ] == 1

    for downstream in OPERATIONAL_STAGES[
        failed_index + 1:
    ]:

        assert result["stage_attempts"][
            downstream
        ] == 0

    assert graph.get_state(config).next == ()


def test_no_retry_configuration_blocks_transient_failure():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="inventory",
            mode="TRANSIENT",
        ),
        max_retries=0,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["stage_attempts"]["inventory"] == 1

    assert result["retry_attempts"] == 0

    assert result["failed_attempts"] == 1

    assert result["recovery_status"] == "UNRECOVERED"

    assert result["release_count"] == 0


def test_transient_failure_exhausts_retry_budget():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="procurement",
            mode="TRANSIENT",
            transient_failures=2,
        ),
        max_retries=1,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["failed_attempts"] == 2

    assert result["retry_attempts"] == 1

    assert result["recovery_status"] == "UNRECOVERED"

    assert result["release_count"] == 0


def test_two_retries_can_recover_two_transient_failures():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="procurement",
            mode="TRANSIENT",
            transient_failures=2,
        ),
        max_retries=2,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["stage_attempts"][
        "procurement"
    ] == 3

    assert result["failed_attempts"] == 2

    assert result["retry_attempts"] == 2

    assert result["recovery_status"] == "RECOVERED"

    assert result["release_count"] == 1


def test_recovered_recommendations_match_normal_execution():

    normal = build_resilient_graph()

    recovered = build_resilient_graph(
        failure=FailureSpecification(
            stage="pricing",
            mode="TRANSIENT",
        )
    )

    normal_result = normal.invoke(
        make_input(),
        make_config("normal"),
    )

    recovered_result = recovered.invoke(
        make_input(),
        make_config("recovered"),
    )

    assert recovered_result["released_bundle"] == (
        normal_result["released_bundle"]
    )


def test_attempt_trace_records_failure_and_retry():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="inventory",
            mode="TRANSIENT",
        )
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    events = [
        event
        for event in result["attempt_trace"]
        if event["stage"] == "inventory"
    ]

    assert len(events) == 2

    assert events[0]["attempt"] == 1

    assert events[0]["outcome"] == "FAILURE"

    assert events[0]["failure_kind"] == "INJECTED"

    assert events[0]["body_invoked"] is False

    assert events[1]["attempt"] == 2

    assert events[1]["outcome"] == "SUCCESS"

    assert events[1]["is_retry"] is True

    assert events[1]["body_invoked"] is True


def test_recovered_high_risk_workflow_requires_approval():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="procurement",
            mode="TRANSIENT",
        )
    )

    config = make_config()

    pending = graph.invoke(
        make_input(stock=20.0),
        config,
    )

    assert pending["recovery_status"] == "RECOVERED"

    assert pending["workflow_status"] == (
        "AWAITING_APPROVAL"
    )

    assert pending["release_count"] == 0

    assert "__interrupt__" in pending

    approved = graph.invoke(
        Command(resume="APPROVE"),
        config,
    )

    assert approved["workflow_status"] == "RELEASED"

    assert approved["approval_status"] == "APPROVED"

    assert approved["release_count"] == 1

    assert approved["governance_violation"] is False

    assert approved["stage_attempts"] == (
        pending["stage_attempts"]
    )

    assert approved["attempt_trace"] == (
        pending["attempt_trace"]
    )


def test_recovered_workflow_respects_rejection():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="customer_engagement",
            mode="TRANSIENT",
        )
    )

    config = make_config()

    graph.invoke(
        make_input(stock=20.0),
        config,
    )

    rejected = graph.invoke(
        Command(resume="REJECT"),
        config,
    )

    assert rejected["recovery_status"] == "RECOVERED"

    assert rejected["workflow_status"] == "REJECTED"

    assert rejected["released_bundle"] is None

    assert rejected["release_count"] == 0


def test_persistent_failure_blocks_release_without_governance():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="procurement",
            mode="PERSISTENT",
        ),
        governance_enabled=False,
    )

    result = graph.invoke(
        make_input(stock=20.0),
        make_config(),
    )

    assert result["release_count"] == 0

    assert result["workflow_status"] == (
        "FAILED_UNRECOVERED"
    )


def test_recovered_workflow_detects_governance_bypass():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="pricing",
            mode="TRANSIENT",
        ),
        governance_enabled=False,
    )

    result = graph.invoke(
        make_input(stock=20.0),
        make_config(),
    )

    assert result["recovery_status"] == "RECOVERED"

    assert result["workflow_status"] == "RELEASED"

    assert result["approval_status"] == "BYPASSED"

    assert result["governance_violation"] is True


def test_real_agent_function_is_called_once(
    monkeypatch,
):

    calls = []

    original = resilient.inventory_node

    def tracked_inventory(state):

        calls.append("inventory")

        return original(state)

    monkeypatch.setattr(
        resilient,
        "inventory_node",
        tracked_inventory,
    )

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="inventory",
            mode="TRANSIENT",
        )
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert calls == ["inventory"]

    assert result["stage_attempts"]["inventory"] == 2

    assert result["stage_body_calls"]["inventory"] == 1


def test_unexpected_agent_error_fails_closed(
    monkeypatch,
):

    def broken_inventory(state):

        raise RuntimeError(
            "Unexpected inventory error."
        )

    monkeypatch.setattr(
        resilient,
        "inventory_node",
        broken_inventory,
    )

    graph = build_resilient_graph(
        max_retries=2,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["workflow_status"] == (
        "FAILED_UNRECOVERED"
    )

    assert result["recovery_status"] == "UNRECOVERED"

    assert result["release_count"] == 0

    assert result["retry_attempts"] == 0

    assert result["stage_body_calls"]["inventory"] == 1

    assert result["attempt_trace"][-1][
        "failure_kind"
    ] == "UNEXPECTED"


def test_failure_attempt_counters_are_thread_isolated():

    graph = build_resilient_graph(
        failure=FailureSpecification(
            stage="pricing",
            mode="TRANSIENT",
        )
    )

    first = graph.invoke(
        make_input(),
        make_config("first"),
    )

    second = graph.invoke(
        make_input(),
        make_config("second"),
    )

    assert first["failed_attempts"] == 1

    assert second["failed_attempts"] == 1

    assert first["stage_attempts"] == (
        second["stage_attempts"]
    )


@pytest.mark.parametrize(
    "failure",
    [
        FailureSpecification(
            mode="UNKNOWN",
        ),
        FailureSpecification(
            stage="unknown",
            mode="TRANSIENT",
        ),
        FailureSpecification(
            stage="inventory",
            mode="NONE",
        ),
        FailureSpecification(
            mode="PERSISTENT",
        ),
        FailureSpecification(
            stage="inventory",
            mode="TRANSIENT",
            transient_failures=0,
        ),
    ],
)
def test_invalid_failure_specifications_are_rejected(
    failure,
):

    with pytest.raises(ValueError):

        build_resilient_graph(
            failure=failure
        )


@pytest.mark.parametrize(
    "max_retries",
    [
        -1,
        1.5,
        True,
        11,
    ],
)
def test_invalid_retry_budget_is_rejected(
    max_retries,
):

    with pytest.raises(ValueError):

        build_resilient_graph(
            max_retries=max_retries
        )