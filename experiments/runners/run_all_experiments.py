from __future__ import annotations

import subprocess
import sys


EXPERIMENTS = [
    (
        "Baseline",
        "experiments.baseline.run_baseline",
    ),
    (
        "Single Agent",
        "experiments.single_agent.run_single_agent",
    ),
    (
        "Multi Agent",
        "experiments.multi_agent.run_multi_agent",
    ),
    (
        "Coordination",
        "experiments.coordination.run_coordination",
    ),
    (
        "Governance",
        "experiments.governance.run_governance",
    ),
    (
        "Resilience",
        "experiments.resilience.run_resilience",
    ),
    (
        "Resource Constraints",
        "experiments.resource_constraints."
        "run_resource_constraints",
    ),
    (
        "Ablation",
        "experiments.ablation.run_ablation",
    ),
    (
        "Scenarios",
        "experiments.scenarios.run_scenarios",
    ),
]


def main() -> None:

    failures = []

    for name, module in EXPERIMENTS:

        print()
        print("=" * 70)
        print(
            f"RUNNING EXPERIMENT: {name}"
        )
        print("=" * 70)

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                module,
            ],
            check=False,
        )

        if result.returncode != 0:

            failures.append(name)

            print(
                f"\nFAILED: {name}"
            )

        else:

            print(
                f"\nCOMPLETED: {name}"
            )

    print()
    print("=" * 70)
    print("EXPERIMENT SUITE SUMMARY")
    print("=" * 70)

    if failures:

        print(
            "\nFailed experiments:"
        )

        for failure in failures:
            print(
                f"  - {failure}"
            )

        raise SystemExit(1)

    print(
        "\nAll experiments completed successfully."
    )


if __name__ == "__main__":
    main()