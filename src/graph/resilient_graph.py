from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.graph.basic_graph import (
    demand_node,
    inventory_node,
    pricing_node,
    procurement_node,
    customer_node,
)

from src.graph.governed_graph import (
    GovernedRetailState,
    RetailWorkflowInput,
    initialise_workflow,
    classify_governance,
    route_after_governance,
    approval_node,
    route_after_approval,
    release_recommendations,
)


OPERATIONAL_STAGES = (
    "demand_sensing",
    "inventory",
    "pricing",
    "procurement",
    "customer_engagement",
)


class InjectedStageFailure(RuntimeError):

    """
    Controlled exception used for experimental
    failure injection.
    """


@dataclass(frozen=True)
class FailureSpecification:

    stage: str | None = None
    mode: str = "NONE"
    transient_failures: int = 1

    def validate(self) -> None:

        if self.mode not in (
            "NONE",
            "TRANSIENT",
            "PERSISTENT",
        ):

            raise ValueError(
                "Unsupported failure mode."
            )

        if self.mode == "NONE":

            if self.stage is not None:

                raise ValueError(
                    "NONE mode requires no failure stage."
                )

        elif self.stage not in OPERATIONAL_STAGES:

            raise ValueError(
                "Invalid operational failure stage."
            )

        if (
            type(self.transient_failures) is not int
            or self.transient_failures < 1
        ):

            raise ValueError(
                "transient_failures must be a positive integer."
            )

    def should_fail(
        self,
        stage: str,
        attempt: int,
    ) -> bool:

        if self.stage != stage:

            return False

        if self.mode == "PERSISTENT":

            return True

        if self.mode == "TRANSIENT":

            return (
                attempt <= self.transient_failures
            )

        return False


class ResilientRetailState(
    GovernedRetailState,
    total=False,
):

    failure_stage: str | None
    failure_mode: str
    transient_failures: int
    max_retries: int

    stage_attempts: dict[str, int]
    stage_successes: dict[str, int]
    stage_body_calls: dict[str, int]

    attempt_trace: list[dict[str, Any]]

    failed_attempts: int
    retry_attempts: int

    recovery_status: str
    stage_outcome: str


def initialise_resilient_workflow(
    state: ResilientRetailState,
    failure: FailureSpecification,
    max_retries: int,
    governance_enabled: bool,
) -> ResilientRetailState:

    initial = initialise_workflow(state)

    return {
        **initial,

        "governance_enabled": governance_enabled,

        "demand_forecast": None,
        "inventory_recommendation": None,
        "pricing_recommendation": None,
        "procurement_recommendation": None,
        "customer_recommendation": None,

        "failure_stage": failure.stage,
        "failure_mode": failure.mode,

        "transient_failures": (
            failure.transient_failures
        ),

        "max_retries": max_retries,

        "stage_attempts": {
            stage: 0
            for stage in OPERATIONAL_STAGES
        },

        "stage_successes": {
            stage: 0
            for stage in OPERATIONAL_STAGES
        },

        "stage_body_calls": {
            stage: 0
            for stage in OPERATIONAL_STAGES
        },

        "attempt_trace": [],
        "failed_attempts": 0,
        "retry_attempts": 0,

        "recovery_status": "NOT_REQUIRED",
        "stage_outcome": "NOT_STARTED",
    }


def make_resilient_stage(
    stage: str,
    agent_function: Callable,
    failure: FailureSpecification,
    max_retries: int,
):

    """
    Wrap an operational agent in a measurable,
    bounded recovery mechanism.

    Each invocation represents an actual execution
    of a LangGraph operational node.

    Controlled faults are injected before the
    underlying agent function is called.
    """

    def execute_stage(
        state: ResilientRetailState,
    ) -> ResilientRetailState:

        attempts = dict(
            state["stage_attempts"]
        )

        successes = dict(
            state["stage_successes"]
        )

        body_calls = dict(
            state["stage_body_calls"]
        )

        trace = list(
            state["attempt_trace"]
        )

        attempts[stage] += 1

        attempt = attempts[stage]

        retry_attempts = (
            state["retry_attempts"]
            + int(attempt > 1)
        )

        failed_attempts = state[
            "failed_attempts"
        ]

        updates = {}

        body_invoked = False
        failure_kind = None
        failure_message = None

        try:

            if failure.should_fail(
                stage,
                attempt,
            ):

                raise InjectedStageFailure(
                    f"Injected {failure.mode} failure "
                    f"at {stage}, attempt {attempt}."
                )

            body_invoked = True

            body_calls[stage] += 1

            updates = agent_function(
                deepcopy(state)
            )

        except InjectedStageFailure as exc:

            failure_kind = "INJECTED"

            failure_message = str(exc)

        except Exception as exc:

            failure_kind = "UNEXPECTED"

            failure_message = (
                f"{type(exc).__name__}: {exc}"
            )

        if failure_kind is None:

            successes[stage] += 1

            recovery_status = state[
                "recovery_status"
            ]

            if attempt > 1:

                recovery_status = "RECOVERED"

            stage_outcome = "SUCCESS"

            workflow_status = "RUNNING"

            attempt_outcome = "SUCCESS"

            errors = list(
                state.get("errors", [])
            )

        else:

            failed_attempts += 1

            attempt_outcome = "FAILURE"

            errors = list(
                state.get("errors", [])
            )

            can_retry = (
                failure_kind == "INJECTED"
                and attempt <= max_retries
            )

            if can_retry:

                recovery_status = "RETRYING"

                workflow_status = "RECOVERING"

                stage_outcome = "RETRY"

            else:

                recovery_status = "UNRECOVERED"

                workflow_status = "FAILED_UNRECOVERED"

                stage_outcome = "FAILED"

                errors.append(
                    failure_message
                )

        trace.append(
            {
                "stage": stage,
                "attempt": attempt,
                "is_retry": attempt > 1,
                "body_invoked": body_invoked,
                "outcome": attempt_outcome,
                "failure_kind": failure_kind,
                "failure_message": failure_message,
            }
        )

        result = {
            **updates,

            "stage_attempts": attempts,
            "stage_successes": successes,
            "stage_body_calls": body_calls,

            "attempt_trace": trace,

            "failed_attempts": failed_attempts,
            "retry_attempts": retry_attempts,

            "recovery_status": recovery_status,
            "workflow_status": workflow_status,
            "stage_outcome": stage_outcome,

            "errors": errors,
        }

        if stage_outcome == "FAILED":

            result.update(
                {
                    "recommendations_ready": False,
                    "released_bundle": None,
                    "release_count": 0,
                    "approval_status": "UNASSESSED",
                }
            )

        return result

    return execute_stage


def route_after_stage(
    state: ResilientRetailState,
) -> str:

    return state["stage_outcome"]


def build_resilient_graph(
    failure: FailureSpecification | None = None,
    max_retries: int = 1,
    governance_enabled: bool = True,
):

    """
    Construct a five-agent LangGraph workflow with
    bounded stage-local recovery and governance.

    max_retries=0 disables retry recovery.

    max_retries=1 permits one retry after the
    initial failed attempt.
    """

    if failure is None:

        failure = FailureSpecification()

    failure.validate()

    if (
        type(max_retries) is not int
        or not 0 <= max_retries <= 10
    ):

        raise ValueError(
            "max_retries must be an integer "
            "between zero and ten."
        )

    if not isinstance(
        governance_enabled,
        bool,
    ):

        raise TypeError(
            "governance_enabled must be Boolean."
        )

    def initialise(
        state: ResilientRetailState,
    ) -> ResilientRetailState:

        return initialise_resilient_workflow(
            state,
            failure,
            max_retries,
            governance_enabled,
        )

    def governance(
        state: ResilientRetailState,
    ) -> ResilientRetailState:

        if not all(
            state["stage_successes"][stage] == 1
            for stage in OPERATIONAL_STAGES
        ):

            raise RuntimeError(
                "All operational agents must "
                "complete before governance."
            )

        return classify_governance(
            state,
            governance_enabled,
        )

    def release(
        state: ResilientRetailState,
    ) -> ResilientRetailState:

        if state["recovery_status"] in (
            "RETRYING",
            "UNRECOVERED",
        ):

            raise RuntimeError(
                "Release blocked by unresolved failure."
            )

        if not all(
            state["stage_successes"][stage] == 1
            for stage in OPERATIONAL_STAGES
        ):

            raise RuntimeError(
                "Incomplete operational workflow."
            )

        return release_recommendations(
            state,
            governance_enabled,
        )

    operational_nodes = {
        "demand_sensing": demand_node,
        "inventory": inventory_node,
        "pricing": pricing_node,
        "procurement": procurement_node,
        "customer_engagement": customer_node,
    }

    builder = StateGraph(
        ResilientRetailState,
        input_schema=RetailWorkflowInput,
    )

    builder.add_node(
        "initialise",
        initialise,
    )

    for stage in OPERATIONAL_STAGES:

        builder.add_node(
            stage,
            make_resilient_stage(
                stage=stage,
                agent_function=operational_nodes[stage],
                failure=failure,
                max_retries=max_retries,
            ),
        )

    builder.add_node(
        "governance",
        governance,
    )

    builder.add_node(
        "approval",
        approval_node,
    )

    builder.add_node(
        "release",
        release,
    )

    builder.add_edge(
        START,
        "initialise",
    )

    builder.add_edge(
        "initialise",
        OPERATIONAL_STAGES[0],
    )

    for index, stage in enumerate(
        OPERATIONAL_STAGES
    ):

        next_stage = (
            OPERATIONAL_STAGES[index + 1]
            if index + 1 < len(OPERATIONAL_STAGES)
            else "governance"
        )

        builder.add_conditional_edges(
            stage,
            route_after_stage,
            {
                "SUCCESS": next_stage,
                "RETRY": stage,
                "FAILED": END,
            },
        )

    builder.add_conditional_edges(
        "governance",
        route_after_governance,
        {
            "approval": "approval",
            "release": "release",
        },
    )

    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "release": "release",
            "stop": END,
        },
    )

    builder.add_edge(
        "release",
        END,
    )

    return builder.compile(
        checkpointer=InMemorySaver()
    )


if __name__ == "__main__":

    initial_state = {
        "request": "Evaluate resilient retail operations",

        "sales_data": [10.0] * 7,

        "inventory_data": {
            "current_stock": 21.0,
        },

        "pricing_data": {
            "current_price": 100.0,
        },
    }

    specifications = [
        FailureSpecification(),

        FailureSpecification(
            stage="procurement",
            mode="TRANSIENT",
        ),

        FailureSpecification(
            stage="procurement",
            mode="PERSISTENT",
        ),
    ]

    for index, failure in enumerate(
        specifications
    ):

        graph = build_resilient_graph(
            failure=failure,
            max_retries=1,
        )

        config = {
            "configurable": {
                "thread_id": f"recovery-demo-{index}",
            }
        }

        result = graph.invoke(
            initial_state,
            config,
        )

        print("\n" + "=" * 60)

        print(
            "Failure mode:",
            failure.mode,
        )

        print(
            "Failure stage:",
            failure.stage,
        )

        print(
            "Workflow status:",
            result["workflow_status"],
        )

        print(
            "Recovery status:",
            result["recovery_status"],
        )

        print(
            "Stage attempts:",
            result["stage_attempts"],
        )

        print(
            "Successful stages:",
            sum(
                result["stage_successes"].values()
            ),
        )

        print(
            "Failed attempts:",
            result["failed_attempts"],
        )

        print(
            "Retry attempts:",
            result["retry_attempts"],
        )

        print(
            "Release count:",
            result["release_count"],
        )