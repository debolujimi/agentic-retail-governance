from __future__ import annotations

import json

from copy import deepcopy

import pandas as pd
import pytest

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.reports.generate_enhanced_tables import (
    load_report_data,
    build_publication_tables,
    generate_factorial_outcomes,
    write_publication_tables,
)


@pytest.fixture(scope="module")
def dataset():

    return load_report_data(
        "synthetic"
    )


@pytest.fixture(scope="module")
def tables(dataset):

    return build_publication_tables(
        [dataset]
    )


def test_verified_dataset_loaded(dataset):

    assert dataset["dataset"] == "synthetic"

    assert len(dataset["forecasting_summary"]) == 4

    assert len(dataset["topology_summary"]) == 44


def test_all_publication_tables_generated(tables):

    assert len(tables) == 10

    assert sum(
        filename.startswith("tableS")
        for filename in tables
    ) == 4


def test_experimental_design_table(tables):

    table = tables[
        "table1_experimental_design.csv"
    ]

    row = table.iloc[0]

    assert row["product_series"] == 10

    assert row["days_per_series"] == 365

    assert row["total_daily_observations"] == 3650

    assert row["forecast_predictions"] == 2240

    assert row["governance_environments"] == 3360

    assert row["topology_result_observations"] == 21120


def test_forecasting_performance_table(tables):

    table = tables[
        "table2_forecasting_performance.csv"
    ]

    assert len(table) == 4

    assert (
        table["test_predictions"] == 560
    ).all()

    assert table.iloc[0]["model"] == "RANDOM_FOREST"


def test_primary_mase_effect_table(tables):

    table = tables[
        "table3_paired_mase_effects.csv"
    ]

    assert len(table) == 3

    assert (
        table["metric"] == "mase"
    ).all()

    assert (
        table["paired_series"] == 10
    ).all()


def test_secondary_mae_effect_table(tables):

    table = tables[
        "tableS1_paired_mae_effects.csv"
    ]

    assert len(table) == 3

    assert (
        table["metric"] == "mae"
    ).all()


def test_governance_results_preserved(tables):

    table = tables[
        "table4_governance_outcomes.csv"
    ]

    enforced = table[
        table["condition"] == "ENFORCED_INITIAL"
    ].iloc[0]

    disabled = table[
        table["condition"] == "DISABLED"
    ].iloc[0]

    assert enforced["governance_violations"] == 0

    assert disabled["governance_violations"] == 2240

    assert disabled[
        "violation_rate_required_pct"
    ] == 100.0


def test_factorial_summary_coverage(tables):

    table = tables[
        "table5_factorial_topology_outcomes.csv"
    ]

    assert len(table) == 12

    assert table["observations"].sum() == 21120

    assert table["governance_violations"].sum() == 0


def test_no_failure_recovery_rate_is_undefined(tables):

    table = tables[
        "table5_factorial_topology_outcomes.csv"
    ]

    rows = table[
        table["failure_mode"] == "NONE"
    ]

    assert rows[
        "recovery_rate_pct"
    ].isna().all()


def test_transient_recovery_policy_comparison(tables):

    table = tables[
        "table5_factorial_topology_outcomes.csv"
    ]

    transient = table[
        table["failure_mode"] == "TRANSIENT"
    ]

    local = transient[
        transient["recovery_policy"] == "STAGE_LOCAL"
    ]

    restart = transient[
        transient["recovery_policy"] == "FULL_RESTART"
    ]

    assert (
        local["mean_agent_function_calls"] == 5.0
    ).all()

    assert (
        restart["mean_agent_function_calls"] == 7.0
    ).all()

    assert (
        restart["mean_recomputed_successes"] == 2.0
    ).all()


def test_matched_procurement_effect(tables):

    table = tables[
        "table6_matched_function_call_effects.csv"
    ]

    row = table[
        (table["failure_mode"] == "TRANSIENT")
        & (table["failure_stage"] == "procurement")
    ].iloc[0]

    assert row[
        "extra_calls_full_restart_five_agent"
    ] == 3.0

    assert row[
        "extra_calls_full_restart_single_agent"
    ] == 3.0

    assert row[
        "architecture_recovery_interaction"
    ] == 0.0

    assert row["matched_environments"] == 480


def test_complete_supplementary_topology_outputs(
    tables,
):

    assert len(
        tables[
            "tableS3_topology_by_failure_stage.csv"
        ]
    ) == 44

    assert len(
        tables[
            "tableS4_factorial_effects.csv"
        ]
    ) == 275


def test_duplicate_datasets_rejected(dataset):

    with pytest.raises(ValueError):

        build_publication_tables(
            [dataset, dataset]
        )


def test_pooling_equal_topology_replica(dataset):

    replica = deepcopy(dataset)

    replica["dataset"] = "test_replica"

    replica["topology_summary"][
        "dataset"
    ] = "test_replica"

    table = generate_factorial_outcomes(
        [dataset, replica]
    )

    assert len(table) == 12

    assert table["observations"].sum() == 42240

    assert (
        table["datasets"] == 2
    ).all()


def test_pooling_different_outcomes_rejected(dataset):

    replica = deepcopy(dataset)

    replica["dataset"] = "test_replica"

    replica["topology_summary"][
        "dataset"
    ] = "test_replica"

    replica["topology_summary"].loc[
        0,
        "mean_agent_function_calls",
    ] += 1.0

    with pytest.raises(ValueError):

        generate_factorial_outcomes(
            [dataset, replica]
        )


def test_publication_manifest_and_checksums(
    dataset,
    tables,
    tmp_path,
):

    manifest = write_publication_tables(
        tables=tables,

        datasets=[dataset],

        output_dir=tmp_path,
    )

    assert manifest["datasets"] == [
        "synthetic"
    ]

    assert len(
        manifest["output_checksums"]
    ) == 10

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        path = tmp_path / filename

        assert path.exists()

        assert calculate_sha256(path) == checksum

        frame = pd.read_csv(path)

        assert len(frame) == manifest[
            "output_rows"
        ][filename]

    saved = json.loads(
        (
            tmp_path
            / "publication_tables_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert saved == manifest