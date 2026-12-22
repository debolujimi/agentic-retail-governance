from __future__ import annotations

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
    RetailWorkflowInput,
    classify_governance,
    route_after_governance,
    approval_node,
    route_after_approval,
    release_recommendations,
)

from src.graph.resilient_graph import (
    OPERATIONAL_STAGES,
    FailureSpecification,
    ResilientRetailState,
    initialise_resilient_workflow,
    make_resilient_stage,
)


ARCHITECTURES = (
    "FIVE_AGENT",
    "SINGLE_AGENT",
)

RECOVERY_POLICIES = (
    "STAGE_LOCAL",
    "FULL_RESTART",
)


class MatchedArchitectureState(
    ResilientRetailState,
    total=False,
):

    architecture: str
    recovery_policy: str

    next_stage: str

    completed_stages: list[str]

    operational_node_invocations: int

    recomputed_successes: int

    restart_count: int


def build_matched_architecture_graph(
    architecture: str,
    recovery_policy: str,
    failure: FailureSpecification | None = None,
    max_retries: int = 1,
    governance_enabled: bool = True,
):

    """
    Build functionally equivalent operational workflows.

    FIVE_AGENT:
        Five independently routed LangGraph nodes.

    SINGLE_AGENT:
        A single composite operational LangGraph node
        executing the same five decision functions.

    STAGE_LOCAL:
        Retain completed operational outputs.

    FULL_RESTART:
        Discard operational outputs and restart
        from demand sensing.

    All configurations share the same operational
    functions, failure specification and governance.
    """

    if architecture not in ARCHITECTURES:

        raise ValueError(
            "Unsupported architecture."
        )

    if recovery_policy not in RECOVERY_POLICIES:

        raise ValueError(
            "Unsupported recovery policy."
        )

    if (
        type(max_retries) is not int
        or not 0 <= max_retries <= 3
    ):

        raise ValueError(
            "max_retries must be an integer "
            "between zero and three."
        )

    if not isinstance(
        governance_enabled,
        bool,
    ):

        raise TypeError(
            "governance_enabled must be Boolean."
        )

    if failure is None:

        failure = FailureSpecification()

    failure.validate()

    functions = {
        "demand_sensing": demand_node,
        "inventory": inventory_node,
        "pricing": pricing_node,
        "procurement": procurement_node,
        "customer_engagement": customer_node,
    }

    stage_functions = {
        stage: make_resilient_stage(
            stage=stage,
            agent_function=functions[stage],
            failure=failure,
            max_retries=max_retries,
        )

        for stage in OPERATIONAL_STAGES
    }

    def initialise(
        state: MatchedArchitectureState,
    ) -> MatchedArchitectureState:

        initial = initialise_resilient_workflow(
            state,
            failure,
            max_retries,
            governance_enabled,
        )

        return {
            **initial,

            "architecture": architecture,

            "recovery_policy": recovery_policy,

            "next_stage": OPERATIONAL_STAGES[0],

            "completed_stages": [],

            "operational_node_invocations": 0,

            "recomputed_successes": 0,

            "restart_count": 0,
        }

    def execute_one_stage(
        state: MatchedArchitectureState,
        stage: str,
    ) -> MatchedArchitectureState:

        if state["next_stage"] != stage:

            raise RuntimeError(
                "Unexpected operational stage."
            )

        completed = list(
            state["completed_stages"]
        )

        starts_recovery = (
            state["stage_outcome"] == "RETRY"
        )

        recovery_attempts = (
            state["retry_attempts"]
            + int(starts_recovery)
        )

        restart_count = (
            state["restart_count"]
            + int(
                starts_recovery
                and recovery_policy == "FULL_RESTART"
            )
        )

        updates = stage_functions[stage](
            state
        )

        result = {
            **state,
            **updates,
        }

        # In the matched experiment, recovery
        # attempts count entries into a recovery
        # pass, rather than repeated computations.

        result["retry_attempts"] = (
            recovery_attempts
        )

        result["restart_count"] = (
            restart_count
        )

        result["recomputed_successes"] = sum(
            max(0, count - 1)

            for count in result[
                "stage_successes"
            ].values()
        )

        trace = list(
            result["attempt_trace"]
        )

        latest_event = dict(
            trace[-1]
        )

        latest_event[
            "is_repeated_stage_attempt"
        ] = latest_event.pop(
            "is_retry"
        )

        latest_event[
            "starts_recovery_attempt"
        ] = starts_recovery

        trace[-1] = latest_event

        result["attempt_trace"] = trace

        outcome = result["stage_outcome"]

        if outcome == "SUCCESS":

            completed.append(stage)

            stage_index = (
                OPERATIONAL_STAGES.index(stage)
            )

            if (
                stage_index + 1
                < len(OPERATIONAL_STAGES)
            ):

                result["next_stage"] = (
                    OPERATIONAL_STAGES[
                        stage_index + 1
                    ]
                )

                result["recovery_status"] = (
                    "RETRYING"
                    if result["failed_attempts"] > 0
                    else "NOT_REQUIRED"
                )

            else:

                result["next_stage"] = "governance"

                result["recovery_status"] = (
                    "RECOVERED"
                    if result["failed_attempts"] > 0
                    else "NOT_REQUIRED"
                )

        elif outcome == "RETRY":

            if recovery_policy == "FULL_RESTART":

                completed = []

                result.update(
                    {
                        "next_stage":
                            OPERATIONAL_STAGES[0],

                        "demand_forecast": None,

                        "inventory_recommendation": None,

                        "pricing_recommendation": None,

                        "procurement_recommendation": None,

                        "customer_recommendation": None,

                        "decision_trace": [],

                        "recommendations_ready": False,
                    }
                )

            else:

                result["next_stage"] = stage

        else:

            result["next_stage"] = "stop"

        result["completed_stages"] = completed

        return result

    def make_individual_node(stage: str):

        def individual_node(
            state: MatchedArchitectureState,
        ) -> MatchedArchitectureState:

            result = execute_one_stage(
                state,
                stage,
            )

            result[
                "operational_node_invocations"
            ] = (
                state["operational_node_invocations"]
                + 1
            )

            return result

        return individual_node

    def composite_node(
        state: MatchedArchitectureState,
    ) -> MatchedArchitectureState:

        working = dict(state)

        working[
            "operational_node_invocations"
        ] += 1

        while (
            working["next_stage"]
            in OPERATIONAL_STAGES
        ):

            stage = working["next_stage"]

            working = execute_one_stage(
                working,
                stage,
            )

            if working["stage_outcome"] != "SUCCESS":

                break

        return working

    def route_individual(
        state: MatchedArchitectureState,
    ) -> str:

        return state["next_stage"]

    def route_composite(
        state: MatchedArchitectureState,
    ) -> str:

        if state["next_stage"] == "stop":

            return "stop"

        if state["next_stage"] == "governance":

            return "governance"

        return "composite"

    def governance(
        state: MatchedArchitectureState,
    ) -> MatchedArchitectureState:

        if state["completed_stages"] != list(
            OPERATIONAL_STAGES
        ):

            raise RuntimeError(
                "Incomplete operational pass."
            )

        return classify_governance(
            state,
            governance_enabled,
        )

    def release(
        state: MatchedArchitectureState,
    ) -> MatchedArchitectureState:

        if state["completed_stages"] != list(
            OPERATIONAL_STAGES
        ):

            raise RuntimeError(
                "Release blocked by incomplete "
                "operational execution."
            )

        if state["recovery_status"] in (
            "RETRYING",
            "UNRECOVERED",
        ):

            raise RuntimeError(
                "Release blocked by unresolved failure."
            )

        return release_recommendations(
            state,
            governance_enabled,
        )

    builder = StateGraph(
        MatchedArchitectureState,
        input_schema=RetailWorkflowInput,
    )

    builder.add_node(
        "initialise",
        initialise,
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

    if architecture == "FIVE_AGENT":

        for stage in OPERATIONAL_STAGES:

            builder.add_node(
                stage,
                make_individual_node(stage),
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

            retry_target = (
                stage

                if recovery_policy == "STAGE_LOCAL"

                else OPERATIONAL_STAGES[0]
            )

            builder.add_conditional_edges(
                stage,
                route_individual,
                {
                    next_stage: next_stage,

                    retry_target: retry_target,

                    "stop": END,
                },
            )

    else:

        builder.add_node(
            "composite_operations",
            composite_node,
        )

        builder.add_edge(
            "initialise",
            "composite_operations",
        )

        builder.add_conditional_edges(
            "composite_operations",
            route_composite,
            {
                "composite": "composite_operations",

                "governance": "governance",

                "stop": END,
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

    initial = {
        "request": "Matched architecture evaluation",

        "sales_data": [10.0] * 7,

        "inventory_data": {
            "current_stock": 21.0,
        },

        "pricing_data": {
            "current_price": 100.0,
        },
    }

    failure = FailureSpecification(
        stage="procurement",
        mode="TRANSIENT",
    )

    print(
        "\nMATCHED ARCHITECTURE DEMONSTRATION"
    )

    for architecture in ARCHITECTURES:

        for policy in RECOVERY_POLICIES:

            graph = build_matched_architecture_graph(
                architecture=architecture,

                recovery_policy=policy,

                failure=failure,

                max_retries=1,
            )

            config = {
                "configurable": {
                    "thread_id":
                        f"{architecture}-{policy}",
                }
            }

            result = graph.invoke(
                initial,
                config,
            )

            print("\n" + "=" * 60)

            print("Architecture:", architecture)

            print("Recovery policy:", policy)

            print(
                "Workflow status:",
                result["workflow_status"],
            )

            print(
                "Recovery status:",
                result["recovery_status"],
            )

            print(
                "Operational stage attempts:",
                sum(
                    result["stage_attempts"].values()
                ),
            )

            print(
                "Agent function calls:",
                sum(
                    result["stage_body_calls"].values()
                ),
            )

            print(
                "Repeated successful computations:",
                result["recomputed_successes"],
            )

            print(
                "Operational node invocations:",
                result["operational_node_invocations"],
            )

            print(
                "Recovery attempts:",
                result["retry_attempts"],
            )

            print(
                "Full restarts:",
                result["restart_count"],
            )

            print(
                "Release count:",
                result["release_count"],
            )