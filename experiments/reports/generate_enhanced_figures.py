from __future__ import annotations

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import MultipleLocator

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.reports.generate_enhanced_tables import (
    OUTPUT_DIRECTORIES,
)

from experiments.runners.run_enhanced_governance import (
    verify_file_checksum,
)


DPI = 300

DATASET_ORDER = (
    "synthetic",
    "m5",
)

DATASET_LABELS = {
    "synthetic": "Synthetic",
    "m5": "M5",
}

DATASET_COLORS = {
    "synthetic": "#0072B2",
    "m5": "#D55E00",
}

MODEL_ORDER = (
    "NAIVE",
    "MOVING_AVERAGE",
    "SEASONAL_NAIVE",
    "RANDOM_FOREST",
)

MODEL_LABELS = {
    "NAIVE": "Naive",
    "MOVING_AVERAGE": "Moving average",
    "SEASONAL_NAIVE": "Seasonal naive",
    "RANDOM_FOREST": "Random forest",
}

BASELINE_ORDER = (
    "NAIVE",
    "MOVING_AVERAGE",
    "SEASONAL_NAIVE",
)

STAGE_ORDER = (
    "demand_sensing",
    "inventory",
    "pricing",
    "procurement",
    "customer_engagement",
)

STAGE_LABELS = (
    "Demand\nsensing",
    "Inventory",
    "Pricing",
    "Procurement",
    "Customer\nengagement",
)

FAILURE_MODES = (
    "NONE",
    "TRANSIENT",
    "PERSISTENT",
)

FAILURE_LABELS = (
    "No failure",
    "Transient",
    "Persistent",
)

LOCAL_COLOR = "#009E73"

RESTART_COLOR = "#D55E00"

FIVE_AGENT_COLOR = "#0072B2"

SINGLE_AGENT_COLOR = "#999999"

GOVERNANCE_COLOR = "#009E73"

DISABLED_COLOR = "#D55E00"

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def require(condition: bool, message: str) -> None:

    if not condition:
        raise ValueError(message)


def ordered_datasets(
    frame: pd.DataFrame,
) -> list[str]:

    present = set(
        frame["dataset"].unique()
    )

    require(
        bool(present)
        and present.issubset(DATASET_ORDER),
        "Unexpected figure dataset.",
    )

    return [
        name
        for name in DATASET_ORDER
        if name in present
    ]


def load_verified_tables(
    directory: Path,
    selection: str,
) -> tuple[dict[str, pd.DataFrame], dict]:

    manifest_path = (
        directory
        / "publication_tables_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    expected_datasets = (
        ["synthetic", "m5"]
        if selection == "both"
        else [selection]
    )

    require(
        manifest["datasets"] == expected_datasets,
        "Publication dataset selection mismatch.",
    )

    synthetic_only = selection == "synthetic"

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        path = directory / filename

        verify_file_checksum(
            path,
            checksum,
            allow_line_ending_equivalence=(
                synthetic_only
            ),
        )

    for dataset, sources in (
        manifest["source_manifests"].items()
    ):

        for metadata in sources.values():

            verify_file_checksum(
                Path(metadata["manifest"]),

                metadata["sha256"],

                allow_line_ending_equivalence=(
                    dataset == "synthetic"
                ),
            )

    required_files = (
        "table2_forecasting_performance.csv",
        "table3_paired_mase_effects.csv",
        "table4_governance_outcomes.csv",
        "table5_factorial_topology_outcomes.csv",
        "tableS3_topology_by_failure_stage.csv",
    )

    tables = {}

    for filename in required_files:

        require(
            filename in manifest["output_checksums"],
            f"Unverified figure input: {filename}",
        )

        frame = pd.read_csv(
            directory / filename,
            float_precision="round_trip",
        )

        require(
            len(frame)
            == manifest["output_rows"][filename],
            f"Incorrect figure input size: {filename}",
        )

        if "dataset" in frame.columns:

            require(
                set(frame["dataset"])
                == set(expected_datasets),
                f"Dataset coverage mismatch: {filename}",
            )

        tables[filename] = frame

    return tables, manifest


def figure1_forecasting_performance(
    table: pd.DataFrame,
):

    datasets = ordered_datasets(table)

    fig, ax = plt.subplots(
        figsize=(8.6, 4.6),
        layout="constrained",
    )

    positions = np.arange(
        len(MODEL_ORDER)
    )

    width = 0.72 / len(datasets)

    maximum = 0.0

    for index, dataset in enumerate(datasets):

        subset = table[
            table["dataset"] == dataset
        ].set_index("model")

        require(
            subset.index.is_unique
            and set(subset.index) == set(MODEL_ORDER),
            "Incomplete forecasting model coverage.",
        )

        values = subset.loc[
            list(MODEL_ORDER),
            "mean_mase",
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and (values >= 0).all(),
            "Invalid forecasting MASE values.",
        )

        offset = (
            index
            - (len(datasets) - 1) / 2
        ) * width

        bars = ax.bar(
            positions + offset,

            values,

            width=width,

            color=DATASET_COLORS[dataset],

            label=DATASET_LABELS[dataset],

            edgecolor="#333333",

            linewidth=0.4,

            hatch=(
                ""
                if dataset == "synthetic"
                else "//"
            ),
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

        maximum = max(
            maximum,
            float(values.max()),
        )

    ax.set_xticks(
        positions,
        [
            MODEL_LABELS[model]
            for model in MODEL_ORDER
        ],
    )

    ax.set_ylabel(
        "Mean MASE (lower is better)"
    )

    ax.set_ylim(
        0,
        max(1.2, maximum * 1.22),
    )

    ax.legend(
        frameon=False,
        loc="upper right",
    )

    return fig


def figure2_paired_mase_effects(
    table: pd.DataFrame,
):

    datasets = ordered_datasets(table)

    fig, axes = plt.subplots(
        1,

        len(datasets),

        figsize=(
            5.2 * len(datasets),
            3.8,
        ),

        squeeze=False,

        layout="constrained",
    )

    positions = np.arange(
        len(BASELINE_ORDER)
    )

    for dataset, ax in zip(
        datasets,
        axes[0],
    ):

        subset = table[
            table["dataset"] == dataset
        ].set_index("baseline_model")

        require(
            subset.index.is_unique
            and set(subset.index)
            == set(BASELINE_ORDER),
            "Incomplete paired effect coverage.",
        )

        subset = subset.loc[
            list(BASELINE_ORDER)
        ]

        estimates = subset[
            "mean_rf_advantage"
        ].to_numpy(dtype=float)

        lower = subset[
            "bootstrap_lower_95"
        ].to_numpy(dtype=float)

        upper = subset[
            "bootstrap_upper_95"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(
                np.column_stack(
                    [estimates, lower, upper]
                )
            ).all()
            and (lower <= upper).all(),
            "Invalid bootstrap intervals.",
        )

        ax.axvline(
            0,
            color="#333333",
            linestyle="--",
            linewidth=1,
        )

        ax.hlines(
            positions,
            lower,
            upper,
            color=DATASET_COLORS[dataset],
            linewidth=2,
        )

        ax.scatter(
            estimates,
            positions,
            color=DATASET_COLORS[dataset],
            edgecolor="#333333",
            linewidth=0.5,
            s=45,
            zorder=3,
        )

        ax.set_yticks(
            positions,
            [
                MODEL_LABELS[model]
                for model in BASELINE_ORDER
            ],
        )

        ax.set_ylim(
            len(BASELINE_ORDER) - 0.5,
            -0.5,
        )

        ax.set_title(
            DATASET_LABELS[dataset]
        )

        ax.set_xlabel(
            "Baseline MASE − Random forest MASE"
        )

        ax.grid(
            True,
            axis="x",
            alpha=0.20,
        )

        ax.margins(x=0.15)

    caption = (
        "Positive values favour Random forest. "
        "Exploratory 95% paired bootstrap intervals."
    )

    if len(datasets) > 1:

        caption += (
            "\nPanels use different horizontal scales."
        )

    fig.supxlabel(
        caption,
        fontsize=9,
    )

    return fig


def figure3_governance_violations(
    table: pd.DataFrame,
):

    datasets = ordered_datasets(table)

    fig, axes = plt.subplots(
        1,

        len(datasets),

        figsize=(
            4.7 * len(datasets),
            4.7,
        ),

        sharey=True,

        squeeze=False,

        layout="constrained",
    )

    positions = np.arange(2)

    width = 0.34

    for index, (dataset, ax) in enumerate(
        zip(datasets, axes[0])
    ):

        rows = table[
            table["dataset"] == dataset
        ].set_index("condition")

        require(
            rows.index.is_unique
            and {
                "ENFORCED_INITIAL",
                "DISABLED",
            }.issubset(rows.index),
            "Missing governance comparison conditions.",
        )

        enforced = rows.loc[
            "ENFORCED_INITIAL"
        ]

        disabled = rows.loc[
            "DISABLED"
        ]

        require(
            enforced["environments"]
            == disabled["environments"]

            and enforced["approval_required"]
            == disabled["approval_required"],

            "Unmatched governance denominators.",
        )

        all_count = int(
            disabled["environments"]
        )

        sensitive_count = int(
            disabled["approval_required"]
        )

        enforced_values = [
            enforced["violation_rate_all_pct"],
            enforced["violation_rate_required_pct"],
        ]

        disabled_values = [
            disabled["violation_rate_all_pct"],
            disabled["violation_rate_required_pct"],
        ]

        rates = np.asarray(
            enforced_values + disabled_values,
            dtype=float,
        )

        require(
            np.isfinite(rates).all()
            and ((rates >= 0) & (rates <= 100)).all(),
            "Invalid governance violation rates.",
        )

        a = ax.bar(
            positions - width / 2,

            enforced_values,

            width,

            label="Governance enforced",

            color=GOVERNANCE_COLOR,

            edgecolor="#333333",

            linewidth=0.4,
        )

        b = ax.bar(
            positions + width / 2,

            disabled_values,

            width,

            label="Governance disabled",

            color=DISABLED_COLOR,

            edgecolor="#333333",

            linewidth=0.4,

            hatch="//",
        )

        for bars in (a, b):

            ax.bar_label(
                bars,
                fmt="%.1f",
                padding=3,
                fontsize=9,
            )

        ax.set_xticks(
            positions,
            [
                f"All environments\n(n={all_count:,})",

                f"Approval required\n(n={sensitive_count:,})",
            ],
        )

        ax.set_title(
            DATASET_LABELS[dataset]
        )

        ax.set_ylim(
            0,
            115,
        )

        ax.yaxis.set_major_locator(
            MultipleLocator(20)
        )

        if index == 0:

            ax.set_ylabel(
                "Governance violations (%)"
            )

    handles, labels = (
        axes[0][0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )

    return fig


def recovery_function_calls(
    table: pd.DataFrame,
    failure_mode: str,
    policy: str,
) -> list[float]:

    dataset_count = table[
        "dataset"
    ].nunique()

    values = []

    for stage in STAGE_ORDER:

        rows = table[
            (
                table["failure_mode"]
                == failure_mode
            )
            & (
                table["recovery_policy"]
                == policy
            )
            & (
                table["failure_stage"]
                == stage
            )
        ]

        require(
            len(rows) == 2 * dataset_count,

            "Incomplete recovery-policy figure cells.",
        )

        require(
            not rows.duplicated(
                ["dataset", "architecture"]
            ).any(),

            "Duplicate recovery-policy figure cells.",
        )

        calls = rows[
            "mean_agent_function_calls"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(calls).all()

            and np.allclose(
                calls,
                calls[0],
            ),

            "Function calls differ across "
            "matched architectures or datasets.",
        )

        values.append(
            float(calls[0])
        )

    return values


def figure4_recovery_function_calls(
    table: pd.DataFrame,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.4, 4.6),
        sharey=True,
        layout="constrained",
    )

    positions = np.arange(
        len(STAGE_ORDER)
    )

    for index, (mode, ax) in enumerate(
        zip(
            ("TRANSIENT", "PERSISTENT"),
            axes,
        )
    ):

        local = recovery_function_calls(
            table,
            mode,
            "STAGE_LOCAL",
        )

        restart = recovery_function_calls(
            table,
            mode,
            "FULL_RESTART",
        )

        ax.plot(
            positions,
            local,
            color=LOCAL_COLOR,
            marker="o",
            linewidth=2,
            markersize=6,
            label="Stage-local recovery",
        )

        ax.plot(
            positions,
            restart,
            color=RESTART_COLOR,
            marker="s",
            linewidth=2,
            linestyle="--",
            markersize=6,
            label="Full restart",
        )

        ax.set_xticks(
            positions,
            STAGE_LABELS,
        )

        ax.set_title(
            f"{mode.capitalize()} failure"
        )

        ax.set_xlabel(
            "Injected failure stage"
        )

        ax.set_ylim(
            -0.3,
            10,
        )

        ax.yaxis.set_major_locator(
            MultipleLocator(1)
        )

        if index == 0:

            ax.set_ylabel(
                "Operational agent function calls"
            )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )

    return fig


def figure5_operational_node_invocations(
    table: pd.DataFrame,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.4, 4.8),
        sharey=True,
        layout="constrained",
    )

    positions = np.arange(
        len(FAILURE_MODES)
    )

    width = 0.34

    maximum = 0.0

    for ax, policy, title in zip(
        axes,

        (
            "STAGE_LOCAL",
            "FULL_RESTART",
        ),

        (
            "Stage-local recovery",
            "Full restart",
        ),
    ):

        for architecture, color, offset, label in (
            (
                "FIVE_AGENT",
                FIVE_AGENT_COLOR,
                -width / 2,
                "Five-agent",
            ),
            (
                "SINGLE_AGENT",
                SINGLE_AGENT_COLOR,
                width / 2,
                "Single-agent",
            ),
        ):

            rows = table[
                (
                    table["architecture"]
                    == architecture
                )
                & (
                    table["recovery_policy"]
                    == policy
                )
            ].set_index("failure_mode")

            require(
                rows.index.is_unique

                and set(rows.index)
                == set(FAILURE_MODES),

                "Incomplete operational node comparison.",
            )

            values = rows.loc[
                list(FAILURE_MODES),

                "mean_operational_node_invocations",
            ].to_numpy(dtype=float)

            require(
                np.isfinite(values).all()
                and (values >= 0).all(),

                "Invalid operational node counts.",
            )

            bars = ax.bar(
                positions + offset,

                values,

                width,

                color=color,

                label=label,

                edgecolor="#333333",

                linewidth=0.4,

                hatch=(
                    ""
                    if architecture == "FIVE_AGENT"
                    else "//"
                ),
            )

            ax.bar_label(
                bars,
                fmt="%.1f",
                padding=3,
                fontsize=9,
            )

            maximum = max(
                maximum,
                float(values.max()),
            )

        ax.set_xticks(
            positions,
            FAILURE_LABELS,
        )

        ax.set_title(title)

        ax.yaxis.set_major_locator(
            MultipleLocator(1)
        )

    axes[0].set_ylabel(
        "Mean operational graph node invocations"
    )

    axes[0].set_ylim(
        0,
        maximum * 1.20,
    )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )

    fig.supxlabel(
        "Failure-mode means are aggregated across "
        "the five injected failure stages.",
        fontsize=9,
    )

    return fig


FIGURE_SPECIFICATIONS = {
    "figure1_forecasting_performance": (
        figure1_forecasting_performance,

        "table2_forecasting_performance.csv",
    ),

    "figure2_paired_mase_effects": (
        figure2_paired_mase_effects,

        "table3_paired_mase_effects.csv",
    ),

    "figure3_governance_violations": (
        figure3_governance_violations,

        "table4_governance_outcomes.csv",
    ),

    "figure4_recovery_function_calls": (
        figure4_recovery_function_calls,

        "tableS3_topology_by_failure_stage.csv",
    ),

    "figure5_operational_node_invocations": (
        figure5_operational_node_invocations,

        "table5_factorial_topology_outcomes.csv",
    ),
}


def generate_publication_figures(
    table_directory: Path,
    selection: str,
    output_dir: Path | None = None,
) -> dict:

    tables, table_manifest = load_verified_tables(
        table_directory,

        selection,
    )

    if output_dir is None:

        output_dir = (
            table_directory / "figures"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checksums = {}

    sources = {}

    with plt.rc_context(PLOT_STYLE):

        for name, (
            plot_function,
            source_table,
        ) in FIGURE_SPECIFICATIONS.items():

            fig = plot_function(
                tables[source_table]
            )

            try:

                png_path = output_dir / f"{name}.png"

                pdf_path = output_dir / f"{name}.pdf"

                fig.savefig(
                    png_path,

                    dpi=DPI,

                    bbox_inches="tight",

                    facecolor="white",
                )

                fig.savefig(
                    pdf_path,

                    bbox_inches="tight",

                    facecolor="white",

                    metadata={
                        "CreationDate": None,
                        "ModDate": None,
                    },
                )

                for path in (
                    png_path,
                    pdf_path,
                ):

                    checksums[path.name] = (
                        calculate_sha256(path)
                    )

                sources[name] = {
                    "table": source_table,

                    "sha256": table_manifest[
                        "output_checksums"
                    ][source_table],
                }

            finally:

                plt.close(fig)

    manifest = {
        "schema_version": 1,

        "datasets": table_manifest["datasets"],

        "figure_count": len(
            FIGURE_SPECIFICATIONS
        ),

        "png_dpi": DPI,

        "formats": ["png", "pdf"],

        "source_table_manifest_sha256":
            calculate_sha256(
                table_directory
                / "publication_tables_manifest.json"
            ),

        "figure_sources": sources,

        "output_checksums": checksums,
    }

    path = output_dir / "figures_manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    return manifest


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=(
            "synthetic",
            "m5",
            "both",
        ),
        default="both",
    )

    args = parser.parse_args()

    directory = OUTPUT_DIRECTORIES[
        args.dataset
    ]

    print("=" * 70)
    print("PAPER 5 - ENHANCED PUBLICATION FIGURES")
    print("=" * 70)

    print(f"Dataset selection: {args.dataset}")

    manifest = generate_publication_figures(
        directory,
        args.dataset,
    )

    for filename in manifest[
        "output_checksums"
    ]:

        print(f"Generated: {filename}")

    print(
        "\nFigures generated:",
        manifest["figure_count"],
    )

    print("All figure source validations passed.")

    print(
        "Figures saved to:",
        directory / "figures",
    )


if __name__ == "__main__":
    main()