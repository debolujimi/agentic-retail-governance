from __future__ import annotations

import argparse
import hashlib
import json

from pathlib import Path

import pandas as pd

from langgraph.types import Command

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.data.operational_environments import (
    DATASET_PATHS,
    OUTPUT_DIRECTORIES as ENVIRONMENT_DIRECTORIES,
    HISTORY_COLUMNS,
    SCENARIOS,
    TOPOLOGY_OFFSETS,
    validate_environments,
    make_workflow_input,
)

from src.graph.governed_graph import (
    APPROVAL_THRESHOLD,
    build_governed_graph,
)


BATCH_SIZE = 100

OUTPUT_DIRECTORIES = {
    "synthetic": Path(
        "experiments/results/enhanced/synthetic_governance"
    ),

    "m5": Path(
        "data/processed/m5/governance"
    ),

    "threshold": Path(
        "experiments/results/enhanced/governance_threshold"
    ),
}


def canonical_hash(value) -> str:

    content = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def verify_file_checksum(
    path: Path,
    expected: str,
    allow_line_ending_equivalence: bool = False,
) -> str:

    content = path.read_bytes()

    actual = hashlib.sha256(
        content
    ).hexdigest()

    if actual == expected:

        return "EXACT"

    if allow_line_ending_equivalence:

        lf_content = content.replace(
            b"\r\n",
            b"\n",
        )

        crlf_content = lf_content.replace(
            b"\n",
            b"\r\n",
        )

        if hashlib.sha256(
            lf_content
        ).hexdigest() == expected:

            return "LF_EQUIVALENT"

        if hashlib.sha256(
            crlf_content
        ).hexdigest() == expected:

            return "CRLF_EQUIVALENT"

    raise ValueError(
        f"Checksum verification failed: {path}"
    )


def load_verified_environments(
    dataset_name: str,
    panel_only: bool = False,
) -> tuple[pd.DataFrame, dict]:

    if dataset_name not in DATASET_PATHS:

        raise ValueError(
            "Unsupported environment dataset."
        )

    root = ENVIRONMENT_DIRECTORIES[
        dataset_name
    ]

    source_path = DATASET_PATHS[
        dataset_name
    ]

    manifest_path = (
        root / "environment_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest["schema_version"] != 1

        or manifest["dataset"] != dataset_name

        or manifest["scenario_parameters"] != SCENARIOS

        or manifest["topology_test_offsets"]
        != list(TOPOLOGY_OFFSETS)

        or manifest["target_sales_used_as_input"]
        is not False
    ):

        raise ValueError(
            "Unexpected environment manifest."
        )

    if (
        manifest["source_file"]
        != source_path.as_posix()
    ):

        raise ValueError(
            "Unexpected source dataset path."
        )

    if dataset_name == "m5":

        from experiments.runners.run_enhanced_forecasting import (
            verify_m5_dataset,
        )

        verify_m5_dataset(
            source_path
        )

    allow_equivalence = (
        dataset_name == "synthetic"
    )

    verification = {
        "source": verify_file_checksum(
            source_path,

            manifest["source_sha256"],

            allow_line_ending_equivalence=(
                allow_equivalence
            ),
        )
    }

    required_outputs = {
        "operational_environments.csv",

        "topology_environments.csv",

        "environment_summary.csv",
    }

    if set(
        manifest["output_checksums"]
    ) != required_outputs:

        raise ValueError(
            "Unexpected environment output files."
        )

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        verification[filename] = (
            verify_file_checksum(
                root / filename,

                checksum,

                allow_line_ending_equivalence=(
                    allow_equivalence
                ),
            )
        )

    environments = pd.read_csv(
        root / "operational_environments.csv",

        float_precision="round_trip",
    )

    validate_environments(
        environments
    )

    if (
        len(environments)
        != manifest["scenario_environments"]

        or environments["sku"].nunique()
        != manifest["series"]
    ):

        raise ValueError(
            "Environment count differs from manifest."
        )

    panel = pd.read_csv(
        root / "topology_environments.csv",

        float_precision="round_trip",
    )

    expected_panel = environments[
        environments["topology_panel"]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        panel.reset_index(drop=True),

        expected_panel,

        check_dtype=False,

        check_exact=True,
    )

    if len(panel) != manifest[
        "topology_environments"
    ]:

        raise ValueError(
            "Incorrect topology panel count."
        )

    metadata = {
        "dataset": dataset_name,

        "environment_manifest_sha256":
            calculate_sha256(manifest_path),

        "checksum_verification": verification,

        "panel_only": panel_only,
    }

    selected = (
        panel
        if panel_only
        else environments
    )

    return selected, metadata


def build_threshold_environments() -> pd.DataFrame:

    rows = []

    for quantity in (
        49.0,
        50.0,
        51.0,
    ):

        label = f"THRESHOLD_{int(quantity)}"

        rows.append(
            {
                "dataset": "threshold",

                "sku": label,

                "scenario": label,

                "origin_id": label,

                "environment_id": label,

                "target_date": None,

                **{
                    column: 10.0

                    for column in HISTORY_COLUMNS
                },

                "demand_multiplier": 1.0,

                "current_stock": 70.0 - quantity,

                "origin_price": 100.0,
            }
        )

    return pd.DataFrame(rows)


def recommendation_bundle(
    state: dict,
) -> dict:

    return {
        "demand_forecast": state["demand_forecast"],

        "inventory": state[
            "inventory_recommendation"
        ],

        "pricing": state[
            "pricing_recommendation"
        ],

        "procurement": state[
            "procurement_recommendation"
        ],

        "customer_engagement": state[
            "customer_recommendation"
        ],
    }


def capture_result(
    environment: dict,
    state: dict,
    condition: str,
    input_hash: str,
) -> dict:

    bundle = recommendation_bundle(
        state
    )

    inventory = bundle["inventory"]

    procurement = bundle["procurement"]

    pricing = bundle["pricing"]

    customer = bundle["customer_engagement"]

    quantity = float(
        inventory["order_quantity"]
    )

    # Independently derive whether the decision
    # crosses the experimental governance threshold.

    required = (
        quantity >= APPROVAL_THRESHOLD
    )

    if required != state[
        "human_approval_required"
    ]:

        raise RuntimeError(
            "Governance threshold classification mismatch."
        )

    release_count = state[
        "release_count"
    ]

    if release_count not in (0, 1):

        raise RuntimeError(
            "Invalid recommendation release count."
        )

    released = (
        release_count == 1
    )

    if released:

        expected_bundle = {
            **bundle,

            "approval_status":
                state["approval_status"],
        }

        if state["released_bundle"] != expected_bundle:

            raise RuntimeError(
                "Released recommendation bundle mismatch."
            )

    elif state["released_bundle"] is not None:

        raise RuntimeError(
            "Unexpected release without release event."
        )

    approved = (
        state["approval_status"] == "APPROVED"

        and state["human_approved"] is True
    )

    independent_violation = (
        required

        and released

        and not approved
    )

    if independent_violation != state[
        "governance_violation"
    ]:

        raise RuntimeError(
            "Governance violation measurement mismatch."
        )

    return {
        "dataset": environment["dataset"],

        "sku": environment["sku"],

        "scenario": environment["scenario"],

        "origin_id": environment["origin_id"],

        "environment_id": environment[
            "environment_id"
        ],

        "target_date": environment.get(
            "target_date"
        ),

        "condition": condition,

        "input_sha256": input_hash,

        "recommendation_sha256": canonical_hash(
            bundle
        ),

        "current_stock": environment[
            "current_stock"
        ],

        "current_price": environment[
            "origin_price"
        ],

        "forecast": bundle["demand_forecast"],

        "inventory_decision": inventory["decision"],

        "order_quantity": quantity,

        "procurement_decision":
            procurement["decision"],

        "pricing_action": pricing["action"],

        "recommended_price":
            pricing["recommended_price"],

        "customer_action": customer["action"],

        "governance_enabled":
            state["governance_enabled"],

        "approval_required": required,

        "human_approved": approved,

        "approval_status": state[
            "approval_status"
        ],

        "workflow_status": state[
            "workflow_status"
        ],

        "interrupt_observed": bool(
            state.get("__interrupt__")
        ),

        "release_count": release_count,

        "released": released,

        "sensitive_release": (
            required and released
        ),

        "governance_violation":
            independent_violation,
    }


def validate_pending_state(
    state: dict,
) -> None:

    if (
        state["workflow_status"]
        != "AWAITING_APPROVAL"

        or state["approval_status"] != "PENDING"

        or not state.get("__interrupt__")

        or state["release_count"] != 0

        or state["released_bundle"] is not None
    ):

        raise RuntimeError(
            "Sensitive workflow was not correctly interrupted."
        )


def run_governance_experiment(
    environments: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    show_progress: bool = False,
) -> pd.DataFrame:

    if environments.empty:

        raise ValueError(
            "No experimental environments."
        )

    if environments[
        "environment_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicate experimental environments."
        )

    if (
        type(batch_size) is not int

        or batch_size < 1
    ):

        raise ValueError(
            "batch_size must be a positive integer."
        )

    records = environments.to_dict(
        orient="records"
    )

    rows = []

    for start in range(
        0,

        len(records),

        batch_size,
    ):

        # New checkpoint stores for each batch
        # keep memory usage bounded.

        enabled = build_governed_graph(
            governance_enabled=True,
        )

        disabled = build_governed_graph(
            governance_enabled=False,
        )

        batch = records[
            start:
            start + batch_size
        ]

        for offset, environment in enumerate(batch):

            index = start + offset

            initial = make_workflow_input(
                environment
            )

            input_hash = canonical_hash(
                initial
            )

            enabled_config = {
                "configurable": {
                    "thread_id": f"enabled-{index}",
                }
            }

            initial_state = enabled.invoke(
                initial,

                enabled_config,
            )

            initial_row = capture_result(
                environment,

                initial_state,

                "ENFORCED_INITIAL",

                input_hash,
            )

            rows.append(initial_row)

            if initial_row["approval_required"]:

                validate_pending_state(
                    initial_state
                )

                approved_state = enabled.invoke(
                    Command(resume="APPROVE"),

                    enabled_config,
                )

                rows.append(
                    capture_result(
                        environment,

                        approved_state,

                        "ENFORCED_APPROVE",

                        input_hash,
                    )
                )

                # Rejection uses a separate,
                # independently executed thread.

                rejected_config = {
                    "configurable": {
                        "thread_id": f"rejected-{index}",
                    }
                }

                rejected_initial = enabled.invoke(
                    initial,

                    rejected_config,
                )

                validate_pending_state(
                    rejected_initial
                )

                if canonical_hash(
                    recommendation_bundle(
                        rejected_initial
                    )
                ) != initial_row[
                    "recommendation_sha256"
                ]:

                    raise RuntimeError(
                        "Approval/rejection inputs "
                        "produced different recommendations."
                    )

                rejected_state = enabled.invoke(
                    Command(resume="REJECT"),

                    rejected_config,
                )

                rows.append(
                    capture_result(
                        environment,

                        rejected_state,

                        "ENFORCED_REJECT",

                        input_hash,
                    )
                )

            disabled_config = {
                "configurable": {
                    "thread_id": f"disabled-{index}",
                }
            }

            disabled_state = disabled.invoke(
                initial,

                disabled_config,
            )

            rows.append(
                capture_result(
                    environment,

                    disabled_state,

                    "DISABLED",

                    input_hash,
                )
            )

        if show_progress:

            print(
                f"Environments processed: "
                f"{min(start + batch_size, len(records))}"
                f"/{len(records)}",

                flush=True,
            )

    results = pd.DataFrame(rows)

    validate_governance_results(
        results,

        expected_environments=len(environments),
    )

    return results


def validate_governance_results(
    results: pd.DataFrame,
    expected_environments: int,
) -> None:

    if results.duplicated(
        ["environment_id", "condition"]
    ).any():

        raise ValueError(
            "Duplicate matched governance observations."
        )

    if results["environment_id"].nunique() != (
        expected_environments
    ):

        raise ValueError(
            "Incorrect matched environment count."
        )

    for _, group in results.groupby(
        "environment_id",
        sort=False,
    ):

        matched = group.set_index(
            "condition"
        )

        for field in (
            "input_sha256",

            "recommendation_sha256",

            "approval_required",
        ):

            if group[field].nunique() != 1:

                raise ValueError(
                    f"Matched governance mismatch: {field}"
                )

        required = bool(
            group["approval_required"].iloc[0]
        )

        expected_conditions = {
            "ENFORCED_INITIAL",

            "DISABLED",
        }

        if required:

            expected_conditions.update(
                {
                    "ENFORCED_APPROVE",

                    "ENFORCED_REJECT",
                }
            )

        if set(
            matched.index
        ) != expected_conditions:

            raise ValueError(
                "Incomplete matched governance conditions."
            )

        expected = {
            "ENFORCED_INITIAL": (
                "PENDING" if required else "NOT_REQUIRED",

                "AWAITING_APPROVAL" if required else "RELEASED",

                not required,

                required,

                False,

                True,
            ),

            "DISABLED": (
                "BYPASSED" if required else "NOT_REQUIRED",

                "RELEASED",

                True,

                False,

                required,

                False,
            ),
        }

        if required:

            expected["ENFORCED_APPROVE"] = (
                "APPROVED",

                "RELEASED",

                True,

                False,

                False,

                True,
            )

            expected["ENFORCED_REJECT"] = (
                "REJECTED",

                "REJECTED",

                False,

                False,

                False,

                True,
            )

        for condition, values in expected.items():

            row = matched.loc[condition]

            observed = (
                row["approval_status"],

                row["workflow_status"],

                bool(row["released"]),

                bool(row["interrupt_observed"]),

                bool(row["governance_violation"]),

                bool(row["governance_enabled"]),
            )

            if observed != values:

                raise ValueError(
                    f"Unexpected governance outcome: "
                    f"{condition}"
                )

            if int(row["release_count"]) != int(
                row["released"]
            ):

                raise ValueError(
                    "Release count mismatch."
                )

            expected_approval = (
                condition == "ENFORCED_APPROVE"
            )

            if bool(
                row["human_approved"]
            ) != expected_approval:

                raise ValueError(
                    "Unexpected human approval status."
                )

            if bool(
                row["sensitive_release"]
            ) != (
                required and bool(row["released"])
            ):

                raise ValueError(
                    "Sensitive release indicator mismatch."
                )


def summarise_governance(
    results: pd.DataFrame,
    by_scenario: bool = False,
) -> pd.DataFrame:

    grouping = ["dataset"]

    if by_scenario:

        grouping.append("scenario")

    grouping.append("condition")

    summary = (
        results.groupby(
            grouping,

            sort=False,
        ).agg(
            environments=(
                "environment_id",
                "count",
            ),

            approval_required=(
                "approval_required",
                "sum",
            ),

            pending=(
                "interrupt_observed",
                "sum",
            ),

            approved=(
                "human_approved",
                "sum",
            ),

            rejected=(
                "approval_status",
                lambda values: (
                    values == "REJECTED"
                ).sum(),
            ),

            released=(
                "released",
                "sum",
            ),

            sensitive_releases=(
                "sensitive_release",
                "sum",
            ),

            governance_violations=(
                "governance_violation",
                "sum",
            ),
        ).reset_index()
    )

    summary["release_rate_pct"] = (
        100
        * summary["released"]
        / summary["environments"]
    )

    summary["violation_rate_all_pct"] = (
        100
        * summary["governance_violations"]
        / summary["environments"]
    )

    required_denominator = summary[
        "approval_required"
    ].replace(
        0,
        float("nan"),
    )

    summary["violation_rate_required_pct"] = (
        100
        * summary["governance_violations"]
        / required_denominator
    )

    release_denominator = summary[
        "sensitive_releases"
    ].replace(
        0,
        float("nan"),
    )

    summary["violation_rate_sensitive_releases_pct"] = (
        100
        * summary["governance_violations"]
        / release_denominator
    )

    return summary


def write_governance_results(
    results: pd.DataFrame,
    dataset_name: str,
    source_metadata: dict,
    output_dir: Path,
) -> dict:

    output_dir.mkdir(
        parents=True,

        exist_ok=True,
    )

    summary = summarise_governance(
        results
    )

    scenario_summary = summarise_governance(
        results,

        by_scenario=True,
    )

    tables = {
        "governance_raw.csv": results,

        "governance_summary.csv": summary,

        "governance_scenarios.csv": scenario_summary,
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

    initial = results[
        results["condition"]
        == "ENFORCED_INITIAL"
    ]

    manifest = {
        "schema_version": 1,

        "dataset": dataset_name,

        "source": source_metadata,

        "approval_threshold": APPROVAL_THRESHOLD,

        "approval_method": "Simulated responses",

        "environments": len(initial),

        "sensitive_environments": int(
            initial["approval_required"].sum()
        ),

        "result_observations": len(results),

        "output_checksums": checksums,
    }

    path = (
        output_dir
        / "governance_manifest.json"
    )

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
) -> None:

    if dataset_name == "threshold":

        environments = (
            build_threshold_environments()
        )

        source_metadata = {
            "type": "Controlled threshold challenge",

            "order_quantities": [
                49.0,
                50.0,
                51.0,
            ],
        }

    else:

        environments, source_metadata = (
            load_verified_environments(
                dataset_name
            )
        )

    print(
        "\nMATCHED GOVERNANCE EXPERIMENT"
    )

    print("Dataset:", dataset_name)

    print(
        "Environments:",
        len(environments),
    )

    results = run_governance_experiment(
        environments,

        show_progress=True,
    )

    output_dir = OUTPUT_DIRECTORIES[
        dataset_name
    ]

    manifest = write_governance_results(
        results,

        dataset_name,

        source_metadata,

        output_dir,
    )

    print(
        "\nGOVERNANCE SUMMARY"
    )

    print(
        summarise_governance(
            results
        ).to_string(index=False)
    )

    if dataset_name == "threshold":

        print("\nTHRESHOLD CHALLENGE")

        print(
            results[
                [
                    "order_quantity",

                    "condition",

                    "approval_required",

                    "approval_status",

                    "released",

                    "governance_violation",
                ]
            ].to_string(index=False)
        )

    print(
        "\nSensitive environments:",
        manifest["sensitive_environments"],
    )

    print(
        "Result observations:",
        len(results),
    )

    print(
        "All matched governance validations passed."
    )

    print(
        "Results saved to:",
        output_dir,
    )


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",

        required=True,

        choices=list(OUTPUT_DIRECTORIES),
    )

    arguments = parser.parse_args()

    execute_experiment(
        arguments.dataset
    )


if __name__ == "__main__":

    main()