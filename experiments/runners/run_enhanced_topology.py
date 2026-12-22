from __future__ import annotations

import argparse
import json

from copy import deepcopy
from itertools import product
from pathlib import Path

import pandas as pd

from langgraph.types import Command

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.data.operational_environments import (
    make_workflow_input,
)

from experiments.runners.run_enhanced_governance import (
    canonical_hash,
    load_verified_environments,
    recommendation_bundle,
    validate_pending_state,
)

from src.graph.governed_graph import (
    APPROVAL_THRESHOLD,
)

from src.graph.resilient_graph import (
    FailureSpecification,
    OPERATIONAL_STAGES,
)

from src.graph.matched_architecture_graph import (
    ARCHITECTURES,
    RECOVERY_POLICIES,
    build_matched_architecture_graph,
)


BATCH_SIZE = 100

MAX_RETRIES = 1

CONFIGURATIONS = tuple(
    product(
        ARCHITECTURES,
        RECOVERY_POLICIES,
    )
)

FAILURE_CASES = (
    FailureSpecification(),
    *(
        FailureSpecification(
            stage=stage,
            mode=mode,
        )
        for mode in ("TRANSIENT", "PERSISTENT")
        for stage in OPERATIONAL_STAGES
    ),
)

OBSERVATIONS_PER_ENVIRONMENT = (
    len(CONFIGURATIONS)
    * len(FAILURE_CASES)
)

OUTPUT_DIRECTORIES = {
    "synthetic": Path(
        "experiments/results/enhanced/synthetic_topology"
    ),
    "m5": Path(
        "data/processed/m5/topology"
    ),
}

METADATA_COLUMNS = (
    "dataset",
    "sku",
    "scenario",
    "origin_id",
    "environment_id",
    "target_date",
)

EXECUTION_COUNTERS = (
    "stage_attempts",
    "stage_successes",
    "stage_body_calls",
    "attempt_trace",
    "failed_attempts",
    "retry_attempts",
    "restart_count",
    "recomputed_successes",
    "operational_node_invocations",
    "completed_stages",
)


def require(condition: bool, message: str) -> None:

    if not condition:
        raise ValueError(message)


def failure_label(
    failure: FailureSpecification,
) -> str:

    return failure.stage or "NONE"


def expected_attempt_trace(
    failure_mode: str,
    failure_stage: str,
    recovery_policy: str,
) -> list[tuple[str, str]]:

    """
    Independent reference sequence for the controlled
    failure model.

    Used only for post-execution validation.
    """

    require(
        recovery_policy in RECOVERY_POLICIES,
        "Invalid recovery policy.",
    )

    successful_pass = [
        (stage, "SUCCESS")
        for stage in OPERATIONAL_STAGES
    ]

    if failure_mode == "NONE":

        require(
            failure_stage == "NONE",
            "No-failure condition has a failure stage.",
        )

        return successful_pass

    require(
        failure_mode in ("TRANSIENT", "PERSISTENT"),
        "Invalid failure mode.",
    )

    require(
        failure_stage in OPERATIONAL_STAGES,
        "Invalid failure stage.",
    )

    stage_index = OPERATIONAL_STAGES.index(
        failure_stage
    )

    prefix = successful_pass[:stage_index]

    failed_event = (
        failure_stage,
        "FAILURE",
    )

    trace = [
        *prefix,
        failed_event,
    ]

    if recovery_policy == "FULL_RESTART":

        trace.extend(prefix)

    if failure_mode == "TRANSIENT":

        trace.extend(
            successful_pass[stage_index:]
        )

    else:

        trace.append(failed_event)

    return trace


def validate_execution_counters(
    state: dict,
) -> None:

    """
    Reconcile cumulative graph counters with the
    recorded execution events.
    """

    trace = state["attempt_trace"]

    for stage in OPERATIONAL_STAGES:

        events = [
            event
            for event in trace
            if event["stage"] == stage
        ]

        require(
            state["stage_attempts"][stage]
            == len(events),
            f"Attempt count mismatch: {stage}",
        )

        require(
            state["stage_successes"][stage]
            == sum(
                event["outcome"] == "SUCCESS"
                for event in events
            ),
            f"Success count mismatch: {stage}",
        )

        require(
            state["stage_body_calls"][stage]
            == sum(
                bool(event["body_invoked"])
                for event in events
            ),
            f"Agent function count mismatch: {stage}",
        )

        require(
            [
                event["attempt"]
                for event in events
            ]
            == list(range(1, len(events) + 1)),
            f"Invalid attempt numbering: {stage}",
        )

    require(
        len(trace)
        == sum(state["stage_attempts"].values()),
        "Total stage attempt count mismatch.",
    )

    require(
        state["failed_attempts"]
        == sum(
            event["outcome"] == "FAILURE"
            for event in trace
        ),
        "Failed attempt count mismatch.",
    )

    require(
        state["retry_attempts"]
        == sum(
            bool(event["starts_recovery_attempt"])
            for event in trace
        ),
        "Recovery attempt count mismatch.",
    )

    require(
        state["recomputed_successes"]
        == sum(
            max(0, count - 1)
            for count in state["stage_successes"].values()
        ),
        "Recomputation count mismatch.",
    )


def execute_configuration(
    graph,
    workflow_input: dict,
    thread_id: str,
) -> tuple[dict, bool]:

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 100,
    }

    state = graph.invoke(
        deepcopy(workflow_input),
        config=config,
    )

    interrupted = bool(
        state.get("__interrupt__")
    )

    if interrupted:

        validate_pending_state(state)

        before_approval = deepcopy(
            {
                key: state[key]
                for key in EXECUTION_COUNTERS
            }
        )

        state = graph.invoke(
            Command(resume="APPROVE"),
            config=config,
        )

        after_approval = {
            key: state[key]
            for key in EXECUTION_COUNTERS
        }

        require(
            before_approval == after_approval,
            "Approval unexpectedly repeated "
            "operational computations.",
        )

    require(
        not state.get("__interrupt__"),
        "Workflow remains interrupted.",
    )

    validate_execution_counters(state)

    return state, interrupted


def capture_result(
    environment: dict,
    workflow_input: dict,
    state: dict,
    interrupted: bool,
    architecture: str,
    recovery_policy: str,
    failure: FailureSpecification,
) -> dict:

    completed = (
        state["completed_stages"]
        == list(OPERATIONAL_STAGES)
        and state["recommendations_ready"]
    )

    released = (
        state["workflow_status"] == "RELEASED"
    )

    classified = (
        state["approval_status"] != "UNASSESSED"
    )

    approval_required = (
        bool(state["human_approval_required"])
        if classified
        else None
    )

    bundle_hash = None
    order_quantity = None

    if released:

        bundle = recommendation_bundle(state)

        released_bundle = state["released_bundle"]

        require(
            isinstance(released_bundle, dict),
            "Released recommendation bundle missing.",
        )

        require(
            bundle == {
                key: released_bundle[key]
                for key in bundle
            },
            "Released recommendations differ "
            "from operational recommendations.",
        )

        order_quantity = float(
            state["inventory_recommendation"][
                "order_quantity"
            ]
        )

        bundle_hash = canonical_hash(bundle)

    else:

        require(
            state["released_bundle"] is None,
            "Unsuccessful workflow released a bundle.",
        )

    trace = state["attempt_trace"]

    result = {
        **{
            column: environment[column]
            for column in METADATA_COLUMNS
        },

        "architecture": architecture,

        "recovery_policy": recovery_policy,

        "failure_mode": failure.mode,

        "failure_stage": failure_label(failure),

        "input_sha256": canonical_hash(
            workflow_input
        ),

        "recommendation_sha256": bundle_hash,

        "workflow_status": state["workflow_status"],

        "recovery_status": state["recovery_status"],

        "operational_completed": bool(completed),

        "released": released,

        "release_count": state["release_count"],

        "approval_required": approval_required,

        "approval_interrupt_observed": interrupted,

        "approval_status": state["approval_status"],

        "human_approved": bool(
            state["human_approved"]
        ),

        "governance_violation": bool(
            state["governance_violation"]
        ),

        "order_quantity": order_quantity,

        "stage_attempts": sum(
            state["stage_attempts"].values()
        ),

        "successful_stage_executions": sum(
            state["stage_successes"].values()
        ),

        "agent_function_calls": sum(
            state["stage_body_calls"].values()
        ),

        "completed_stage_count": len(
            state["completed_stages"]
        ),

        "failed_attempts": state["failed_attempts"],

        "retry_attempts": state["retry_attempts"],

        "restart_count": state["restart_count"],

        "recomputed_successes": (
            state["recomputed_successes"]
        ),

        "operational_node_invocations": (
            state["operational_node_invocations"]
        ),

        "attempt_trace_sha256": canonical_hash(trace),

        "attempt_trace": json.dumps(
            trace,
            sort_keys=True,
            separators=(",", ":"),
        ),
    }

    return result


def run_topology_experiment(
    environments: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    show_progress: bool = False,
) -> pd.DataFrame:

    require(
        not environments.empty,
        "At least one environment is required.",
    )

    require(
        type(batch_size) is int and batch_size > 0,
        "Batch size must be a positive integer.",
    )

    require(
        not environments["environment_id"].duplicated().any(),
        "Duplicate environment identifiers.",
    )

    records = environments.to_dict(
        orient="records"
    )

    workflow_inputs = [
        make_workflow_input(environment)
        for environment in records
    ]

    rows = []

    total_conditions = (
        len(CONFIGURATIONS)
        * len(FAILURE_CASES)
    )

    completed_conditions = 0

    for failure in FAILURE_CASES:

        for architecture, recovery_policy in CONFIGURATIONS:

            for start in range(
                0,
                len(records),
                batch_size,
            ):

                # Compile a fresh graph per batch to
                # bound in-memory checkpoint growth.

                graph = build_matched_architecture_graph(
                    architecture=architecture,
                    recovery_policy=recovery_policy,
                    failure=failure,
                    max_retries=MAX_RETRIES,
                    governance_enabled=True,
                )

                end = min(
                    start + batch_size,
                    len(records),
                )

                for index in range(start, end):

                    environment = records[index]

                    workflow_input = workflow_inputs[index]

                    state, interrupted = execute_configuration(
                        graph,
                        workflow_input,
                        thread_id=f"environment-{index}",
                    )

                    rows.append(
                        capture_result(
                            environment=environment,
                            workflow_input=workflow_input,
                            state=state,
                            interrupted=interrupted,
                            architecture=architecture,
                            recovery_policy=recovery_policy,
                            failure=failure,
                        )
                    )

                del graph

            completed_conditions += 1

            if show_progress:

                print(
                    f"[{completed_conditions}/{total_conditions}] "
                    f"{architecture} | "
                    f"{recovery_policy} | "
                    f"{failure.mode} | "
                    f"{failure_label(failure)} | "
                    f"{len(rows)} observations",
                    flush=True,
                )

    results = pd.DataFrame(rows)

    validate_topology_results(
        results,
        environments,
    )

    return results


def validate_topology_results(
    results: pd.DataFrame,
    environments: pd.DataFrame,
) -> None:

    expected_count = (
        len(environments)
        * OBSERVATIONS_PER_ENVIRONMENT
    )

    require(
        len(results) == expected_count,
        "Incorrect factorial observation count.",
    )

    expected_conditions = {
        (
            architecture,
            policy,
            failure.mode,
            failure_label(failure),
        )
        for architecture, policy in CONFIGURATIONS
        for failure in FAILURE_CASES
    }

    condition_columns = [
        "architecture",
        "recovery_policy",
        "failure_mode",
        "failure_stage",
    ]

    require(
        not results.duplicated(
            ["environment_id", *condition_columns]
        ).any(),
        "Duplicate matched execution.",
    )

    source_records = {
        row["environment_id"]: row
        for row in environments.to_dict(
            orient="records"
        )
    }

    require(
        set(results["environment_id"])
        == set(source_records),
        "Environment coverage mismatch.",
    )

    for environment_id, group in results.groupby(
        "environment_id",
        sort=False,
    ):

        actual_conditions = set(
            group[condition_columns].itertuples(
                index=False,
                name=None,
            )
        )

        require(
            actual_conditions == expected_conditions,
            "Incomplete factorial matching.",
        )

        source = source_records[environment_id]

        expected_hash = canonical_hash(
            make_workflow_input(source)
        )

        require(
            group["input_sha256"].eq(
                expected_hash
            ).all(),
            "Matched inputs differ.",
        )

        for column in ("dataset", "sku", "scenario", "origin_id"):

            require(
                group[column].eq(source[column]).all(),
                f"Environment metadata differs: {column}",
            )

        successful = group[group["released"]]

        require(
            len(successful) == 24,
            "Incorrect successful execution count.",
        )

        require(
            successful["recommendation_sha256"]
            .notna().all()
            and successful["recommendation_sha256"]
            .nunique() == 1,
            "Equivalent configurations produced "
            "different recommendations.",
        )

        require(
            successful["approval_required"].nunique()
            == 1,
            "Governance classification differs "
            "between equivalent configurations.",
        )

    for row in results.itertuples(index=False):

        expected = expected_attempt_trace(
            row.failure_mode,
            row.failure_stage,
            row.recovery_policy,
        )

        trace = json.loads(row.attempt_trace)

        actual = [
            (event["stage"], event["outcome"])
            for event in trace
        ]

        require(
            actual == expected,
            "Unexpected operational execution sequence.",
        )

        require(
            canonical_hash(trace)
            == row.attempt_trace_sha256,
            "Execution trace checksum mismatch.",
        )

        for index, event in enumerate(trace):

            success = (
                event["outcome"] == "SUCCESS"
            )

            require(
                bool(event["body_invoked"]) == success,
                "Unexpected function invocation.",
            )

            require(
                event["failure_kind"]
                == (None if success else "INJECTED"),
                "Unexpected failure type.",
            )

            starts_recovery = (
                index > 0
                and trace[index - 1]["outcome"]
                == "FAILURE"
            )

            require(
                event["starts_recovery_attempt"]
                == starts_recovery,
                "Invalid recovery transition.",
            )

        expected_successes = sum(
            outcome == "SUCCESS"
            for _, outcome in expected
        )

        expected_failures = (
            len(expected) - expected_successes
        )

        expected_recomputed = (
            expected_successes
            - len(
                {
                    stage
                    for stage, outcome in expected
                    if outcome == "SUCCESS"
                }
            )
        )

        has_failure = row.failure_mode != "NONE"

        persistent = (
            row.failure_mode == "PERSISTENT"
        )

        expected_restarts = int(
            has_failure
            and row.recovery_policy == "FULL_RESTART"
        )

        expected_nodes = (
            len(expected)
            if row.architecture == "FIVE_AGENT"
            else 1 + int(has_failure)
        )

        expected_completed_stages = (
            OPERATIONAL_STAGES.index(row.failure_stage)
            if persistent
            else len(OPERATIONAL_STAGES)
        )

        require(
            row.stage_attempts == len(expected),
            "Incorrect total stage attempts.",
        )

        require(
            row.agent_function_calls
            == expected_successes,
            "Incorrect agent function calls.",
        )

        require(
            row.successful_stage_executions
            == expected_successes,
            "Incorrect successful stage executions.",
        )

        require(
            row.completed_stage_count
            == expected_completed_stages,
            "Incorrect completed stage count.",
        )

        require(
            row.failed_attempts == expected_failures,
            "Incorrect failure count.",
        )

        require(
            row.retry_attempts == int(has_failure),
            "Incorrect recovery attempts.",
        )

        require(
            row.restart_count == expected_restarts,
            "Incorrect full restart count.",
        )

        require(
            row.recomputed_successes
            == expected_recomputed,
            "Incorrect recomputation count.",
        )

        require(
            row.operational_node_invocations
            == expected_nodes,
            "Incorrect operational graph node count.",
        )

        require(
            not row.governance_violation,
            "Governance violation detected.",
        )

        if persistent:

            require(
                row.workflow_status == "FAILED_UNRECOVERED"
                and row.recovery_status == "UNRECOVERED"
                and not row.operational_completed
                and not row.released
                and row.release_count == 0
                and not row.approval_interrupt_observed
                and row.approval_status == "UNASSESSED"
                and not row.human_approved
                and pd.isna(row.approval_required)
                and pd.isna(row.recommendation_sha256),
                "Persistent failure did not terminate safely.",
            )

        else:

            expected_recovery = (
                "RECOVERED"
                if has_failure
                else "NOT_REQUIRED"
            )

            require(
                row.workflow_status == "RELEASED"
                and row.recovery_status == expected_recovery
                and row.operational_completed
                and row.released
                and row.release_count == 1,
                "Successful execution did not finish correctly.",
            )

            required = (
                row.order_quantity >= APPROVAL_THRESHOLD
            )

            require(
                not pd.isna(row.approval_required)
                and bool(row.approval_required) == required
                and row.approval_interrupt_observed == required
                and row.human_approved == required
                and row.approval_status == (
                    "APPROVED"
                    if required
                    else "NOT_REQUIRED"
                ),
                "Incorrect governed release.",
            )


def summarise_topology(
    results: pd.DataFrame,
    by_scenario: bool = False,
) -> pd.DataFrame:

    grouping = [
        "dataset",
        "architecture",
        "recovery_policy",
        "failure_mode",
        "failure_stage",
    ]

    if by_scenario:
        grouping.append("scenario")

    working = results.assign(
        recovered=results["recovery_status"].eq(
            "RECOVERED"
        )
    )

    summary = (
        working.groupby(
            grouping,
            sort=False,
            dropna=False,
        )
        .agg(
            observations=(
                "environment_id", "size"
            ),
            operational_completion_rate_pct=(
                "operational_completed", "mean"
            ),
            release_rate_pct=(
                "released", "mean"
            ),
            recovery_rate_pct=(
                "recovered", "mean"
            ),
            mean_stage_attempts=(
                "stage_attempts", "mean"
            ),
            mean_agent_function_calls=(
                "agent_function_calls", "mean"
            ),
            mean_recomputed_successes=(
                "recomputed_successes", "mean"
            ),
            mean_operational_node_invocations=(
                "operational_node_invocations", "mean"
            ),
            mean_failed_attempts=(
                "failed_attempts", "mean"
            ),
            mean_retry_attempts=(
                "retry_attempts", "mean"
            ),
            mean_restart_count=(
                "restart_count", "mean"
            ),
            approval_interrupts=(
                "approval_interrupt_observed", "sum"
            ),
            governance_violations=(
                "governance_violation", "sum"
            ),
        )
        .reset_index()
    )

    rate_columns = [
        "operational_completion_rate_pct",
        "release_rate_pct",
        "recovery_rate_pct",
    ]

    summary[rate_columns] = (
        summary[rate_columns] * 100.0
    )

    # Recovery is not applicable in the absence
    # of an injected failure.

    summary.loc[
        summary["failure_mode"] == "NONE",
        "recovery_rate_pct",
    ] = float("nan")

    return summary


def write_topology_results(
    results: pd.DataFrame,
    dataset_name: str,
    source_metadata: dict,
    output_dir: Path,
) -> dict:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tables = {
        "topology_raw.csv": results,

        "topology_summary.csv": summarise_topology(
            results
        ),

        "topology_scenarios.csv": summarise_topology(
            results,
            by_scenario=True,
        ),
    }

    checksums = {}

    for filename, table in tables.items():

        path = output_dir / filename

        table.to_csv(
            path,
            index=False,
            lineterminator="\n",
        )

        checksums[filename] = calculate_sha256(
            path
        )

    manifest = {
        "schema_version": 1,

        "dataset": dataset_name,

        "source": source_metadata,

        "environments": int(
            results["environment_id"].nunique()
        ),

        "architectures": list(ARCHITECTURES),

        "recovery_policies": list(RECOVERY_POLICIES),

        "configuration_count": len(CONFIGURATIONS),

        "failure_condition_count": len(FAILURE_CASES),

        "operational_stages": list(OPERATIONAL_STAGES),

        "max_retries": MAX_RETRIES,

        "transient_failures": 1,

        "failure_injection": (
            "Before operational agent function invocation"
        ),

        "governance_enabled": True,

        "approval_threshold": APPROVAL_THRESHOLD,

        "approval_method": (
            "Simulated APPROVE after observed interrupt"
        ),

        "result_observations": len(results),

        "output_checksums": checksums,
    }

    path = output_dir / "topology_manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    return manifest


def execute_experiment(
    dataset_name: str,
    smoke_test: bool = False,
) -> None:

    environments, metadata = (
        load_verified_environments(
            dataset_name,
            panel_only=True,
        )
    )

    require(
        len(environments) == 480,
        "Expected 480 locked topology environments.",
    )

    if smoke_test:
        environments = environments.head(2).copy()

    print("=" * 70)
    print("PAPER 5 - MATCHED FACTORIAL TOPOLOGY EVALUATION")
    print("=" * 70)

    print(f"Dataset: {dataset_name}")
    print(f"Smoke test: {smoke_test}")
    print(f"Environments: {len(environments)}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Failure conditions: {len(FAILURE_CASES)}")
    print(f"Retry budget: {MAX_RETRIES}")

    print(
        "Expected observations:",
        len(environments)
        * OBSERVATIONS_PER_ENVIRONMENT,
    )

    results = run_topology_experiment(
        environments,
        show_progress=True,
    )

    summary = summarise_topology(results)

    display = summary[
        (summary["failure_mode"] == "NONE")
        | (summary["failure_stage"] == "procurement")
    ]

    columns = [
        "architecture",
        "recovery_policy",
        "failure_mode",
        "failure_stage",
        "release_rate_pct",
        "mean_stage_attempts",
        "mean_agent_function_calls",
        "mean_recomputed_successes",
        "mean_operational_node_invocations",
    ]

    print("\nSELECTED TOPOLOGY RESULTS")
    print(
        display[columns].to_string(index=False)
    )

    print("\nResult observations:", len(results))

    print(
        "Released workflows:",
        int(results["released"].sum()),
    )

    print(
        "Unrecovered workflows:",
        int(
            results["recovery_status"]
            .eq("UNRECOVERED")
            .sum()
        ),
    )

    print(
        "Governance violations:",
        int(results["governance_violation"].sum()),
    )

    print("All matched topology validations passed.")

    if smoke_test:

        print("Smoke test complete. No files written.")

        return

    output_dir = OUTPUT_DIRECTORIES[
        dataset_name
    ]

    write_topology_results(
        results=results,
        dataset_name=dataset_name,
        source_metadata=metadata,
        output_dir=output_dir,
    )

    print(f"Results saved to: {output_dir}")


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=("synthetic", "m5"),
        required=True,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    execute_experiment(
        dataset_name=args.dataset,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()