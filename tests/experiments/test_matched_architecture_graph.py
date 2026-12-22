from __future__ import annotations

from itertools import product

import pytest

from langgraph.types import Command

import src.graph.matched_architecture_graph as matched

from src.graph.governed_graph import (
    build_governed_graph,
)

from src.graph.resilient_graph import (
    OPERATIONAL_STAGES,
    FailureSpecification,
    build_resilient_graph,
)

from src.graph.matched_architecture_graph import (
    ARCHITECTURES,
    RECOVERY_POLICIES,
    build_matched_architecture_graph,
)


CONFIGURATIONS = list(
    product(
        ARCHITECTURES,
        RECOVERY_POLICIES,
    )
)


def make_input(
    stock: float = 21.0,
) -> dict:

    return {
        "request": "Matched architecture test",

        "sales_data": [10.0] * 7,

        "inventory_data": {
            "current_stock": stock,
        },

        "pricing_data": {
            "current_price": 100.0,
        },
    }


def make_config(
    thread_id: str = "matched-test",
) -> dict:

    return {
        "configurable": {
            "thread_id": thread_id,
        }
    }


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
def test_normal_execution_is_functionally_equivalent(
    architecture,
    policy,
):

    reference_graph = build_governed_graph()

    reference = reference_graph.invoke(
        make_input(),
        make_config("reference"),
    )

    graph = build_matched_architecture_graph(
        architecture=architecture,
        recovery_policy=policy,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["released_bundle"] == (
        reference["released_bundle"]
    )

    assert result["completed_stages"] == list(
        OPERATIONAL_STAGES
    )

    assert sum(
        result["stage_attempts"].values()
    ) == 5

    assert sum(
        result["stage_body_calls"].values()
    ) == 5

    assert result["recomputed_successes"] == 0

    assert result["retry_attempts"] == 0

    assert result["restart_count"] == 0

    expected_nodes = (
        5 if architecture == "FIVE_AGENT" else 1
    )

    assert result[
        "operational_node_invocations"
    ] == expected_nodes


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_transient_failure_under_all_configurations(
    architecture,
    policy,
    stage,
):

    failure = FailureSpecification(
        stage=stage,
        mode="TRANSIENT",
    )

    graph = build_matched_architecture_graph(
        architecture=architecture,
        recovery_policy=policy,
        failure=failure,
        max_retries=1,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    upstream_count = (
        OPERATIONAL_STAGES.index(stage)
    )

    expected_recomputation = (
        upstream_count

        if policy == "FULL_RESTART"

        else 0
    )

    expected_attempts = (
        6 + expected_recomputation
    )

    expected_body_calls = (
        5 + expected_recomputation
    )

    assert result["workflow_status"] == "RELEASED"

    assert result["recovery_status"] == "RECOVERED"

    assert result["failed_attempts"] == 1

    assert result["retry_attempts"] == 1

    assert result["release_count"] == 1

    assert result["completed_stages"] == list(
        OPERATIONAL_STAGES
    )

    assert sum(
        result["stage_attempts"].values()
    ) == expected_attempts

    assert sum(
        result["stage_body_calls"].values()
    ) == expected_body_calls

    assert result["recomputed_successes"] == (
        expected_recomputation
    )

    assert result["restart_count"] == int(
        policy == "FULL_RESTART"
    )

    expected_nodes = (
        expected_attempts

        if architecture == "FIVE_AGENT"

        else 2
    )

    assert result[
        "operational_node_invocations"
    ] == expected_nodes


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
@pytest.mark.parametrize(
    "stage",
    OPERATIONAL_STAGES,
)
def test_persistent_failure_under_all_configurations(
    architecture,
    policy,
    stage,
):

    graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy=policy,

        failure=FailureSpecification(
            stage=stage,
            mode="PERSISTENT",
        ),

        max_retries=1,
    )

    result = graph.invoke(
        make_input(),
        make_config(),
    )

    upstream_count = (
        OPERATIONAL_STAGES.index(stage)
    )

    expected_attempts = (
        upstream_count + 2

        if policy == "STAGE_LOCAL"

        else 2 * (upstream_count + 1)
    )

    expected_body_calls = (
        upstream_count

        if policy == "STAGE_LOCAL"

        else 2 * upstream_count
    )

    assert result["workflow_status"] == (
        "FAILED_UNRECOVERED"
    )

    assert result["recovery_status"] == "UNRECOVERED"

    assert result["failed_attempts"] == 2

    assert result["retry_attempts"] == 1

    assert result["release_count"] == 0

    assert result["released_bundle"] is None

    assert result["recommendations_ready"] is False

    assert sum(
        result["stage_attempts"].values()
    ) == expected_attempts

    assert sum(
        result["stage_body_calls"].values()
    ) == expected_body_calls

    assert result["recomputed_successes"] == (
        upstream_count

        if policy == "FULL_RESTART"

        else 0
    )

    for downstream in OPERATIONAL_STAGES[
        upstream_count + 1:
    ]:

        assert result["stage_attempts"][
            downstream
        ] == 0


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
def test_governance_remains_enforced_after_recovery(
    architecture,
    policy,
):

    graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy=policy,

        failure=FailureSpecification(
            stage="procurement",
            mode="TRANSIENT",
        ),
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


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
def test_rejection_blocks_release(
    architecture,
    policy,
):

    graph = build_matched_architecture_graph(
        architecture=architecture,
        recovery_policy=policy,
    )

    config = make_config()

    graph.invoke(
        make_input(stock=20.0),
        config,
    )

    result = graph.invoke(
        Command(resume="REJECT"),
        config,
    )

    assert result["workflow_status"] == "REJECTED"

    assert result["release_count"] == 0

    assert result["released_bundle"] is None


@pytest.mark.parametrize(
    "architecture, policy",
    CONFIGURATIONS,
)
def test_zero_retry_budget_disables_recovery(
    architecture,
    policy,
):

    graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy=policy,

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

    assert result["failed_attempts"] == 1

    assert result["retry_attempts"] == 0

    assert result["restart_count"] == 0

    assert result["recomputed_successes"] == 0

    assert result["release_count"] == 0

    assert result["recovery_status"] == "UNRECOVERED"


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_repeated_recovery_respects_budget(
    architecture,
):

    graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy="FULL_RESTART",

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

    assert result["recovery_status"] == "RECOVERED"

    assert result["retry_attempts"] == 2

    assert result["restart_count"] == 2

    assert result["failed_attempts"] == 2

    assert result["recomputed_successes"] == 6

    assert sum(
        result["stage_attempts"].values()
    ) == 13

    assert result["release_count"] == 1


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_actual_upstream_function_recomputation(
    architecture,
    monkeypatch,
):

    calls = []

    original = matched.demand_node

    def tracked_demand(state):

        calls.append("demand")

        return original(state)

    monkeypatch.setattr(
        matched,
        "demand_node",
        tracked_demand,
    )

    failure = FailureSpecification(
        stage="procurement",
        mode="TRANSIENT",
    )

    local_graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy="STAGE_LOCAL",

        failure=failure,
    )

    local = local_graph.invoke(
        make_input(),
        make_config("local"),
    )

    assert len(calls) == 1

    calls.clear()

    restart_graph = build_matched_architecture_graph(
        architecture=architecture,

        recovery_policy="FULL_RESTART",

        failure=failure,
    )

    restarted = restart_graph.invoke(
        make_input(),
        make_config("restart"),
    )

    assert len(calls) == 2

    assert local["released_bundle"] == (
        restarted["released_bundle"]
    )


def test_five_agent_local_matches_existing_resilient_graph():

    failure = FailureSpecification(
        stage="pricing",
        mode="TRANSIENT",
    )

    original_graph = build_resilient_graph(
        failure=failure,
        max_retries=1,
    )

    original = original_graph.invoke(
        make_input(),
        make_config("original"),
    )

    matched_graph = build_matched_architecture_graph(
        architecture="FIVE_AGENT",

        recovery_policy="STAGE_LOCAL",

        failure=failure,

        max_retries=1,
    )

    result = matched_graph.invoke(
        make_input(),
        make_config("matched"),
    )

    for key in (
        "released_bundle",
        "stage_attempts",
        "stage_body_calls",
        "stage_successes",
        "failed_attempts",
        "retry_attempts",
        "recovery_status",
        "release_count",
    ):

        assert result[key] == original[key]


def test_invalid_architecture_is_rejected():

    with pytest.raises(ValueError):

        build_matched_architecture_graph(
            architecture="INVALID",
            recovery_policy="STAGE_LOCAL",
        )


def test_invalid_recovery_policy_is_rejected():

    with pytest.raises(ValueError):

        build_matched_architecture_graph(
            architecture="FIVE_AGENT",
            recovery_policy="INVALID",
        )


@pytest.mark.parametrize(
    "max_retries",
    [
        -1,
        True,
        1.5,
        4,
    ],
)
def test_invalid_retry_budget_is_rejected(
    max_retries,
):

    with pytest.raises(ValueError):

        build_matched_architecture_graph(
            architecture="FIVE_AGENT",

            recovery_policy="STAGE_LOCAL",

            max_retries=max_retries,
        )