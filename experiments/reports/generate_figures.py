from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt # type: ignore
import numpy as np
import pandas as pd


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "results"
)

PUBLICATION_DIR = (
    RESULTS_DIR
    / "publication"
)

FIGURES_DIR = (
    PUBLICATION_DIR
    / "figures"
)


# -------------------------------------------------------------------
# Source files
# -------------------------------------------------------------------

TABLE1_PATH = (
    PUBLICATION_DIR
    / "table1_forecasting_performance.csv"
)

ROBUSTNESS_SUMMARY_PATH = (
    RESULTS_DIR
    / "robustness_summary.csv"
)

ROBUSTNESS_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_paired_effects.csv"
)

ROBUSTNESS_SCENARIO_EFFECTS_PATH = (
    RESULTS_DIR
    / "robustness_scenario_effects.csv"
)


# -------------------------------------------------------------------
# Output figures
# -------------------------------------------------------------------

FIGURE1_PATH = (
    FIGURES_DIR
    / "figure1_forecasting_performance.png"
)

FIGURE2_PATH = (
    FIGURES_DIR
    / "figure2_resilience_effect_by_scenario.png"
)

FIGURE3_PATH = (
    FIGURES_DIR
    / "figure3_governance_violations.png"
)

FIGURE4_PATH = (
    FIGURES_DIR
    / "figure4_architecture_effects_forest.png"
)


SCENARIO_LABELS = {
    "DEMAND_DROP":
        "Demand drop",

    "NORMAL_DEMAND":
        "Normal demand",

    "DEMAND_SPIKE":
        "Demand spike",

    "STOCK_SHORTAGE":
        "Stock shortage",

    "SEVERE_SHORTAGE":
        "Severe shortage",
}


CONFIGURATION_LABELS = {
    "FULL_SYSTEM":
        "Full system",

    "NO_COORDINATION":
        "No coordination",

    "NO_GOVERNANCE":
        "No governance",

    "NO_RESILIENCE":
        "No resilience",

    "SINGLE_AGENT":
        "Single agent",
}


def require_file(
    path: Path,
) -> None:
    """
    Fail clearly when an expected result file
    is unavailable.
    """

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def save_figure(
    figure: plt.Figure,
    path: Path,
) -> None:
    """
    Save publication figure as high-resolution PNG.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def generate_forecasting_figure() -> None:
    """
    Figure 1.

    Compare forecasting models on MAE and RMSE.

    Lower values indicate better predictive
    performance.
    """

    require_file(
        TABLE1_PATH
    )

    dataframe = pd.read_csv(
        TABLE1_PATH
    )

    dataframe = (
        dataframe
        .sort_values(
            "MAE"
        )
        .reset_index(
            drop=True
        )
    )

    models = (
        dataframe[
            "Model"
        ]
        .tolist()
    )

    x = np.arange(
        len(models)
    )

    width = 0.36

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    mae_bars = axis.bar(
        x - width / 2,
        dataframe["MAE"],
        width,
        label="MAE",
    )

    rmse_bars = axis.bar(
        x + width / 2,
        dataframe["RMSE"],
        width,
        label="RMSE",
    )

    axis.set_title(
        "Forecasting Model Performance"
    )

    axis.set_ylabel(
        "Forecast error"
    )

    axis.set_xlabel(
        "Forecasting model"
    )

    axis.set_xticks(
        x
    )

    axis.set_xticklabels(
        models
    )

    axis.legend()

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.bar_label(
        mae_bars,
        fmt="%.2f",
        padding=3,
        fontsize=9,
    )

    axis.bar_label(
        rmse_bars,
        fmt="%.2f",
        padding=3,
        fontsize=9,
    )

    figure.tight_layout()

    save_figure(
        figure,
        FIGURE1_PATH,
    )


def generate_resilience_figure() -> None:
    """
    Figure 2.

    Plot the operational-completion advantage
    provided by resilience across progressively
    stressful scenarios.
    """

    require_file(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SCENARIO_EFFECTS_PATH
    )

    dataframe = dataframe[
        (
            dataframe[
                "configuration"
            ]
            == "NO_RESILIENCE"
        )
        &
        (
            dataframe[
                "metric"
            ]
            == "operational_completion"
        )
    ].copy()

    scenario_order = [
        "DEMAND_DROP",
        "NORMAL_DEMAND",
        "DEMAND_SPIKE",
        "STOCK_SHORTAGE",
        "SEVERE_SHORTAGE",
    ]

    dataframe[
        "scenario"
    ] = pd.Categorical(
        dataframe[
            "scenario"
        ],
        categories=(
            scenario_order
        ),
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            "scenario"
        )
        .reset_index(
            drop=True
        )
    )

    labels = [
        SCENARIO_LABELS[
            str(scenario)
        ]
        for scenario in dataframe[
            "scenario"
        ].astype(str)
    ]

    effects = dataframe[
        "architecture_advantage_pp"
    ].to_numpy(
        dtype=float
    )

    lower = dataframe[
        "ci_lower_pp"
    ].to_numpy(
        dtype=float
    )

    upper = dataframe[
        "ci_upper_pp"
    ].to_numpy(
        dtype=float
    )

    lower_error = (
        effects
        - lower
    )

    upper_error = (
        upper
        - effects
    )

    x = np.arange(
        len(labels)
    )

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    axis.errorbar(
        x,
        effects,
        yerr=[
            lower_error,
            upper_error,
        ],
        fmt="o-",
        capsize=5,
        linewidth=1.8,
        markersize=7,
    )

    axis.axhline(
        y=0.0,
        linewidth=1.0,
    )

    axis.set_title(
        "Operational Advantage of Resilience Across Stress Scenarios"
    )

    axis.set_ylabel(
        "Completion advantage (percentage points)"
    )

    axis.set_xlabel(
        "Scenario"
    )

    axis.set_xticks(
        x
    )

    axis.set_xticklabels(
        labels,
        rotation=15,
        ha="right",
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    for index, effect in enumerate(
        effects
    ):

        axis.annotate(
            f"{effect:.1f}",
            (
                x[index],
                effect,
            ),
            textcoords=(
                "offset points"
            ),
            xytext=(
                0,
                9,
            ),
            ha="center",
            fontsize=9,
        )

    figure.tight_layout()

    save_figure(
        figure,
        FIGURE2_PATH,
    )


def generate_governance_figure() -> None:
    """
    Figure 3.

    Compare governance violation rates across
    architectures under severe shortage.
    """

    require_file(
        ROBUSTNESS_SUMMARY_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_SUMMARY_PATH
    )

    dataframe = dataframe[
        dataframe[
            "scenario"
        ]
        == "SEVERE_SHORTAGE"
    ].copy()

    configuration_order = [
        "FULL_SYSTEM",
        "NO_COORDINATION",
        "NO_GOVERNANCE",
        "NO_RESILIENCE",
        "SINGLE_AGENT",
    ]

    dataframe[
        "configuration"
    ] = pd.Categorical(
        dataframe[
            "configuration"
        ],
        categories=(
            configuration_order
        ),
        ordered=True,
    )

    dataframe = (
        dataframe
        .sort_values(
            "configuration"
        )
        .reset_index(
            drop=True
        )
    )

    labels = [
        CONFIGURATION_LABELS[
            str(configuration)
        ]
        for configuration in dataframe[
            "configuration"
        ].astype(str)
    ]

    values = dataframe[
        "governance_violation_rate"
    ].to_numpy(
        dtype=float
    )

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = axis.bar(
        labels,
        values,
    )

    axis.set_title(
        "Governance Violations Under Severe Shortage"
    )

    axis.set_ylabel(
        "Governance violation rate (%)"
    )

    axis.set_xlabel(
        "Architecture configuration"
    )

    axis.set_ylim(
        0,
        max(
            100.0,
            values.max()
            + 10.0,
        ),
    )

    axis.tick_params(
        axis="x",
        rotation=15,
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9,
    )

    figure.tight_layout()

    save_figure(
        figure,
        FIGURE3_PATH,
    )


def generate_architecture_forest_figure() -> None:
    """
    Figure 4.

    Forest-style representation of selected
    architecture effects.

    Positive effects always favour FULL_SYSTEM.
    """

    require_file(
        ROBUSTNESS_EFFECTS_PATH
    )

    dataframe = pd.read_csv(
        ROBUSTNESS_EFFECTS_PATH
    )

    selected_effects = [
        (
            "NO_COORDINATION",
            "coordination",
            "No coordination: coordination",
        ),
        (
            "NO_GOVERNANCE",
            "governance_compliance",
            "No governance: compliance",
        ),
        (
            "NO_GOVERNANCE",
            "governance_violation",
            "No governance: violations",
        ),
        (
            "NO_RESILIENCE",
            "operational_completion",
            "No resilience: completion",
        ),
        (
            "NO_RESILIENCE",
            "recovery",
            "No resilience: recovery",
        ),
        (
            "SINGLE_AGENT",
            "operational_completion",
            "Single agent: completion",
        ),
        (
            "SINGLE_AGENT",
            "governance_violation",
            "Single agent: violations",
        ),
        (
            "SINGLE_AGENT",
            "coordination",
            "Single agent: coordination",
        ),
        (
            "SINGLE_AGENT",
            "recovery",
            "Single agent: recovery",
        ),
    ]

    records: list[dict] = []

    for (
        configuration,
        metric,
        label,
    ) in selected_effects:

        rows = dataframe[
            (
                dataframe[
                    "configuration"
                ]
                == configuration
            )
            &
            (
                dataframe[
                    "metric"
                ]
                == metric
            )
        ]

        if rows.empty:
            continue

        row = rows.iloc[0]

        records.append(
            {
                "label":
                    label,

                "effect":
                    float(
                        row[
                            "architecture_advantage_pp"
                        ]
                    ),

                "lower":
                    float(
                        row[
                            "ci_lower_pp"
                        ]
                    ),

                "upper":
                    float(
                        row[
                            "ci_upper_pp"
                        ]
                    ),
            }
        )

    plot_data = pd.DataFrame(
        records
    )

    if plot_data.empty:

        raise ValueError(
            "No architecture effects available "
            "for Figure 4."
        )

    plot_data = (
        plot_data
        .sort_values(
            "effect"
        )
        .reset_index(
            drop=True
        )
    )

    y = np.arange(
        len(plot_data)
    )

    effects = plot_data[
        "effect"
    ].to_numpy(
        dtype=float
    )

    lower = plot_data[
        "lower"
    ].to_numpy(
        dtype=float
    )

    upper = plot_data[
        "upper"
    ].to_numpy(
        dtype=float
    )

    errors = np.vstack(
        [
            effects - lower,
            upper - effects,
        ]
    )

    figure, axis = plt.subplots(
        figsize=(9, 6.5)
    )

    axis.errorbar(
        effects,
        y,
        xerr=errors,
        fmt="o",
        capsize=4,
        markersize=7,
    )

    axis.axvline(
        x=0.0,
        linewidth=1.0,
    )

    axis.set_yticks(
        y
    )

    axis.set_yticklabels(
        plot_data[
            "label"
        ]
    )

    axis.set_xlabel(
        "Architecture advantage over ablated configuration "
        "(percentage points)"
    )

    axis.set_title(
        "Matched Effects of Architectural Component Ablation"
    )

    axis.grid(
        axis="x",
        alpha=0.25,
    )

    for index, effect in enumerate(
        effects
    ):

        axis.annotate(
            f"{effect:.2f}",
            (
                effect,
                y[index],
            ),
            textcoords=(
                "offset points"
            ),
            xytext=(
                7,
                0,
            ),
            va="center",
            fontsize=8,
        )

    figure.tight_layout()

    save_figure(
        figure,
        FIGURE4_PATH,
    )


def main() -> None:

    print("=" * 70)

    print(
        "PAPER 5 — PUBLICATION FIGURE GENERATOR"
    )

    print("=" * 70)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nGenerating Figure 1..."
    )

    generate_forecasting_figure()

    print(
        f"  ✓ {FIGURE1_PATH.name}"
    )

    print(
        "\nGenerating Figure 2..."
    )

    generate_resilience_figure()

    print(
        f"  ✓ {FIGURE2_PATH.name}"
    )

    print(
        "\nGenerating Figure 3..."
    )

    generate_governance_figure()

    print(
        f"  ✓ {FIGURE3_PATH.name}"
    )

    print(
        "\nGenerating Figure 4..."
    )

    generate_architecture_forest_figure()

    print(
        f"  ✓ {FIGURE4_PATH.name}"
    )

    print(
        "\nGenerated publication figures:"
    )

    for path in [
        FIGURE1_PATH,
        FIGURE2_PATH,
        FIGURE3_PATH,
        FIGURE4_PATH,
    ]:

        print(
            f"  {path}"
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PUBLICATION FIGURE GENERATION COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()