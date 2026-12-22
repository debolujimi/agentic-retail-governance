from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.data.operational_environments import (
    HISTORY_COLUMNS,
    TOTAL_DAYS,
    TEST_START,
    TEST_DAYS,
    TOPOLOGY_OFFSETS,
    SCENARIOS,
    build_operational_environments,
    validate_environments,
    make_workflow_input,
    write_operational_environments,
)


def make_dataset(
    n_skus: int = 1,
    m5: bool = False,
) -> pd.DataFrame:

    dates = pd.date_range(
        "2024-01-01",
        periods=TOTAL_DAYS,
        freq="D",
    )

    rows = []

    for index in range(n_skus):

        for position, date in enumerate(dates):

            demand = float(
                (position % 13) + index
            )

            row = {
                "sku": f"SKU-{index + 1:03d}",

                "date": date,

                "demand": demand,

                "price": 10.0 + position / 100,
            }

            if m5:

                row["observed_sales"] = demand

                row["partition"] = (
                    "TRAIN"
                    if position < 255

                    else "VALIDATION"
                    if position < TEST_START

                    else "TEST"
                )

            rows.append(row)

    return pd.DataFrame(rows)


def first_normal(
    environments: pd.DataFrame,
):

    return environments[
        (
            environments["test_offset"] == 0
        )
        &
        (
            environments["scenario"]
            == "NORMAL_DEMAND"
        )
    ].iloc[0]


def test_expected_environment_counts():

    results = build_operational_environments(
        make_dataset(n_skus=2),

        "synthetic",
    )

    assert len(results) == (
        2 * TEST_DAYS * len(SCENARIOS)
    )

    assert results["origin_id"].nunique() == 112

    assert results["environment_id"].is_unique

    assert results["topology_panel"].sum() == 96


def test_first_history_window_is_correct():

    data = make_dataset()

    results = build_operational_environments(
        data,

        "synthetic",
    )

    row = first_normal(results)

    expected = data[
        "demand"
    ].iloc[
        TEST_START - 7:
        TEST_START
    ].tolist()

    history = [
        row[column]

        for column in HISTORY_COLUMNS
    ]

    assert history == expected

    assert row["forecast_origin"] == (
        data.loc[
            TEST_START - 1,
            "date",
        ].date().isoformat()
    )

    assert row["target_date"] == (
        data.loc[
            TEST_START,
            "date",
        ].date().isoformat()
    )


def test_origin_price_is_used():

    data = make_dataset()

    results = build_operational_environments(
        data,

        "synthetic",
    )

    row = first_normal(results)

    expected_price = data.loc[
        TEST_START - 1,

        "price",
    ]

    assert row["origin_price"] == expected_price

    assert row["origin_price"] != data.loc[
        TEST_START,

        "price",
    ]


def test_target_and_future_values_do_not_leak():

    data = make_dataset()

    original = build_operational_environments(
        data,

        "synthetic",
    )

    changed = data.copy()

    changed.loc[
        TEST_START:,
        "demand",
    ] = 99999.0

    changed.loc[
        TEST_START:,
        "price",
    ] = 99999.0

    modified = build_operational_environments(
        changed,

        "synthetic",
    )

    original_first = original[
        original["test_offset"] == 0
    ].reset_index(drop=True)

    modified_first = modified[
        modified["test_offset"] == 0
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_first,

        modified_first,
    )


def test_previous_test_day_can_enter_next_history():

    data = make_dataset()

    data.loc[
        TEST_START,

        "demand",
    ] = 123.0

    results = build_operational_environments(
        data,

        "synthetic",
    )

    second = results[
        (
            results["test_offset"] == 1
        )
        &
        (
            results["scenario"] == "NORMAL_DEMAND"
        )
    ].iloc[0]

    assert second["sales_lag_1"] == 123.0


def test_scenario_multipliers_are_applied_correctly():

    data = make_dataset()

    results = build_operational_environments(
        data,

        "synthetic",
    )

    initial = results[
        results["test_offset"] == 0
    ]

    for _, row in initial.iterrows():

        parameters = SCENARIOS[
            row["scenario"]
        ]

        raw_history = [
            float(row[column])

            for column in HISTORY_COLUMNS
        ]

        expected_stock = (
            np.mean(raw_history)
            * parameters["stock_multiplier"]
        )

        workflow_input = make_workflow_input(
            row
        )

        assert workflow_input[
            "inventory_data"
        ]["current_stock"] == pytest.approx(
            expected_stock
        )

        assert workflow_input["sales_data"] == (
            [
                value
                * parameters["demand_multiplier"]

                for value in raw_history
            ]
        )


def test_zero_history_is_retained():

    data = make_dataset()

    data.loc[
        TEST_START - 7:
        TEST_START - 1,
        "demand",
    ] = 0.0

    results = build_operational_environments(
        data,

        "synthetic",
    )

    first = results[
        results["test_offset"] == 0
    ]

    assert len(first) == len(SCENARIOS)

    assert first["zero_history"].all()

    assert (
        first["base_daily_sales"] == 0
    ).all()

    assert (
        first["current_stock"] == 0
    ).all()


def test_topology_panel_is_balanced_over_weeks():

    assert len(TOPOLOGY_OFFSETS) == 8

    assert {
        offset // 7
        for offset in TOPOLOGY_OFFSETS
    } == set(range(8))

    assert {
        offset % 7
        for offset in TOPOLOGY_OFFSETS
    } == set(range(7))

    results = build_operational_environments(
        make_dataset(),

        "synthetic",
    )

    panel = results[
        results["topology_panel"]
    ]

    assert len(panel) == 48

    assert set(
        panel["test_offset"]
    ) == set(TOPOLOGY_OFFSETS)


def test_source_row_order_does_not_change_results():

    data = make_dataset(
        n_skus=2
    )

    shuffled = data.sample(
        frac=1,

        random_state=42,
    )

    original = build_operational_environments(
        data,

        "synthetic",
    )

    reordered = build_operational_environments(
        shuffled,

        "synthetic",
    )

    pd.testing.assert_frame_equal(
        original,

        reordered,
    )


def test_m5_partition_is_preserved():

    results = build_operational_environments(
        make_dataset(m5=True),

        "m5",
    )

    assert len(results) == 336

    assert results["dataset"].eq("m5").all()


def test_wrong_m5_partition_is_rejected():

    data = make_dataset(
        m5=True
    )

    data.loc[
        TEST_START,

        "partition",
    ] = "TRAIN"

    with pytest.raises(
        ValueError,
        match="Incorrect M5 partition",
    ):

        build_operational_environments(
            data,

            "m5",
        )


def test_m5_sales_alias_mismatch_is_rejected():

    data = make_dataset(
        m5=True
    )

    data.loc[
        0,

        "observed_sales",
    ] = 999.0

    with pytest.raises(
        ValueError,
        match="observed sales",
    ):

        build_operational_environments(
            data,

            "m5",
        )


def test_duplicate_observation_is_rejected():

    data = make_dataset()

    data = pd.concat(
        [
            data,
            data.iloc[[0]],
        ],

        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        build_operational_environments(
            data,

            "synthetic",
        )


def test_incomplete_history_is_rejected():

    data = make_dataset().iloc[:-1]

    with pytest.raises(
        ValueError,
        match="exactly",
    ):

        build_operational_environments(
            data,

            "synthetic",
        )


def test_nonconsecutive_dates_are_rejected():

    data = make_dataset()

    data.loc[
        100:,

        "date",
    ] += pd.Timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="Non-consecutive",
    ):

        build_operational_environments(
            data,

            "synthetic",
        )


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("demand", -1.0),
        ("demand", float("nan")),
        ("demand", float("inf")),
        ("price", 0.0),
        ("price", -1.0),
        ("price", float("nan")),
    ],
)
def test_invalid_source_values_are_rejected(
    column,
    invalid_value,
):

    data = make_dataset()

    data.loc[
        10,

        column,
    ] = invalid_value

    with pytest.raises(ValueError):

        build_operational_environments(
            data,

            "synthetic",
        )


def test_modified_simulated_stock_is_detected():

    results = build_operational_environments(
        make_dataset(),

        "synthetic",
    )

    results.loc[
        0,

        "current_stock",
    ] += 1000.0

    with pytest.raises(
        ValueError,
        match="stock mismatch",
    ):

        validate_environments(
            results
        )


def test_modified_panel_selection_is_detected():

    results = build_operational_environments(
        make_dataset(),

        "synthetic",
    )

    results.loc[
        0,

        "topology_panel",
    ] = False

    with pytest.raises(
        ValueError,
        match="panel selection",
    ):

        validate_environments(
            results
        )


def test_manifest_and_output_checksums(
    tmp_path,
):

    source = tmp_path / "source.csv"

    output = tmp_path / "output"

    data = make_dataset()

    data.to_csv(
        source,

        index=False,
    )

    environments = build_operational_environments(
        data,

        "synthetic",
    )

    manifest = write_operational_environments(
        environments,

        "synthetic",

        source,

        output,
    )

    assert manifest[
        "target_sales_used_as_input"
    ] is False

    assert manifest["scenario_environments"] == 336

    assert manifest["topology_environments"] == 48

    assert manifest["source_sha256"] == (
        calculate_sha256(source)
    )

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        assert calculate_sha256(
            output / filename
        ) == checksum

    assert (
        output / "environment_manifest.json"
    ).exists()

    csv_data = pd.read_csv(
        output / "operational_environments.csv"
    )

    validate_environments(
        csv_data
    )