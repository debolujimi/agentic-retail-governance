from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.data.m5_sampling import (
    calculate_sha256,
    create_sampling_manifest,
    define_window,
    select_training_series,
)


def make_window():

    return define_window(
        [
            f"d_{day}"
            for day in range(1, 1914)
        ]
    )


def make_training_dataset():

    window = make_window()

    rows = []

    for store in ["CA_1", "TX_1"]:

        for item, positive_days in [
            ("ITEM_A", 255),
            ("ITEM_B", 28),
            ("ITEM_C", 27),
        ]:

            row = {
                "id": f"{item}_{store}_validation",
                "item_id": item,
                "dept_id": "FOODS_1",
                "cat_id": "FOODS",
                "store_id": store,
                "state_id": store.split("_")[0],
            }

            row.update(
                {
                    day: int(index < positive_days)
                    for index, day in enumerate(
                        window.train
                    )
                }
            )

            rows.append(row)

    return pd.DataFrame(rows)


def test_window_has_correct_boundaries():

    window = make_window()

    assert len(window.train) == 255
    assert len(window.validation) == 54
    assert len(window.test) == 56

    assert window.train[0] == "d_1549"
    assert window.train[-1] == "d_1803"

    assert window.validation[0] == "d_1804"
    assert window.validation[-1] == "d_1857"

    assert window.test[0] == "d_1858"
    assert window.test[-1] == "d_1913"

    assert len(window.days) == 365


def test_window_rejects_missing_days():

    columns = [
        f"d_{day}"
        for day in range(1, 1914)
        if day != 1803
    ]

    with pytest.raises(ValueError):

        define_window(columns)


def test_window_rejects_insufficient_history():

    with pytest.raises(ValueError):

        define_window(
            ["d_1", "d_2"]
        )


def test_selection_contains_one_eligible_series_per_store():

    window = make_window()

    selected = select_training_series(
        make_training_dataset(),
        window.train,
    )

    assert len(selected) == 2

    assert selected["store_id"].nunique() == 2

    assert (
        selected["training_positive_days"] >= 28
    ).all()


def test_selection_is_reproducible_and_order_independent():

    window = make_window()
    data = make_training_dataset()

    original = select_training_series(
        data,
        window.train,
    )

    shuffled = select_training_series(
        data.sample(
            frac=1,
            random_state=123,
        ),
        window.train,
    )

    pd.testing.assert_frame_equal(
        original,
        shuffled,
    )


def test_selection_is_independent_of_holdout_sales():

    window = make_window()

    first = make_training_dataset()

    second = first.copy()

    first[window.validation[0]] = 100
    first[window.test[0]] = 100

    second[window.validation[0]] = 0
    second[window.test[0]] = 999999

    first_selection = select_training_series(
        first,
        window.train,
    )

    second_selection = select_training_series(
        second,
        window.train,
    )

    pd.testing.assert_frame_equal(
        first_selection,
        second_selection,
    )


def test_selection_rejects_store_without_eligible_series():

    window = make_window()
    data = make_training_dataset()

    data.loc[
        data["store_id"] == "CA_1",
        list(window.train),
    ] = 0

    with pytest.raises(ValueError):

        select_training_series(
            data,
            window.train,
        )


@pytest.mark.parametrize(
    "invalid",
    [np.nan, -1.0],
)
def test_selection_rejects_invalid_training_sales(
    invalid,
):

    window = make_window()
    data = make_training_dataset()

    data[window.train[0]] = (
        data[window.train[0]].astype(float)
    )

    data.loc[0, window.train[0]] = invalid

    with pytest.raises(ValueError):

        select_training_series(
            data,
            window.train,
        )


def test_manifest_records_checksums_and_selection(
    tmp_path,
):

    window = make_window()

    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"

    raw_dir.mkdir()

    training = make_training_dataset()

    # Deliberately non-numeric holdout values demonstrate
    # that selection does not read holdout sales.
    holdout = pd.DataFrame(
        "not_used",
        index=training.index,
        columns=list(
            window.validation + window.test
        ),
    )

    sales = pd.concat(
        [training, holdout],
        axis=1,
    )

    sales_path = (
        raw_dir / "sales_train_validation.csv"
    )

    sales.to_csv(
        sales_path,
        index=False,
    )

    (raw_dir / "calendar.csv").write_text(
        "d,date\n",
        encoding="utf-8",
    )

    (raw_dir / "sell_prices.csv").write_text(
        "store_id,item_id,wm_yr_wk,sell_price\n",
        encoding="utf-8",
    )

    manifest = create_sampling_manifest(
        raw_dir=raw_dir,
        output_dir=output_dir,
        expected_stores=2,
    )

    assert manifest["selection_seed"] == 42

    assert manifest["selected_series_count"] == 2

    assert (
        manifest["raw_files"]
        ["sales_train_validation.csv"]
        ["sha256"]
        == calculate_sha256(sales_path)
    )

    assert (
        output_dir / "selected_series.csv"
    ).is_file()

    stored = json.loads(
        (
            output_dir / "m5_sampling_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert stored == manifest