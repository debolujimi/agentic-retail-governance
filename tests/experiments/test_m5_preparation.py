from __future__ import annotations

import json

import pandas as pd
import pytest

from experiments.data.m5_preparation import (
    prepare_m5_dataset,
)

from experiments.data.m5_sampling import (
    calculate_sha256,
    create_sampling_manifest,
)


def make_raw_dataset(
    tmp_path,
    missing_prices=False,
    invalid_calendar=False,
    duplicate_prices=False,
    negative_test_sales=False,
):

    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"

    raw_dir.mkdir()

    days = [
        f"d_{day}"
        for day in range(1, 366)
    ]

    rows = []

    for store in ["CA_1", "TX_1"]:

        row = {
            "id": f"ITEM_A_{store}_validation",
            "item_id": "ITEM_A",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": store,
            "state_id": store.split("_")[0],
        }

        row.update(
            {
                day: int(index % 3 == 0)
                for index, day in enumerate(days)
            }
        )

        if negative_test_sales:

            row["d_310"] = -1

        rows.append(row)

    pd.DataFrame(rows).to_csv(
        raw_dir / "sales_train_validation.csv",
        index=False,
    )

    dates = list(
        pd.date_range(
            "2024-01-01",
            periods=365,
            freq="D",
        )
    )

    if invalid_calendar:

        dates[100] += pd.Timedelta(days=1)

    calendar = pd.DataFrame(
        {
            "d": days,
            "date": dates,
            "wm_yr_wk": [
                index // 7 + 1
                for index in range(365)
            ],
        }
    )

    calendar.to_csv(
        raw_dir / "calendar.csv",
        index=False,
    )

    price_rows = []

    for store in ["CA_1", "TX_1"]:

        if missing_prices and store == "CA_1":

            continue

        for week in range(1, 54):

            price_rows.append(
                {
                    "store_id": store,
                    "item_id": "ITEM_A",
                    "wm_yr_wk": week,
                    "sell_price": 5.5,
                }
            )

    if duplicate_prices:

        price_rows.append(
            price_rows[0].copy()
        )

    pd.DataFrame(price_rows).to_csv(
        raw_dir / "sell_prices.csv",
        index=False,
    )

    create_sampling_manifest(
        raw_dir=raw_dir,
        output_dir=output_dir,
        expected_stores=2,
    )

    return raw_dir, output_dir


def test_preparation_produces_complete_long_dataset(
    tmp_path,
):

    raw, output = make_raw_dataset(tmp_path)

    data, quality = prepare_m5_dataset(
        raw,
        output,
        expected_stores=2,
    )

    assert len(data) == 730
    assert data["sku"].nunique() == 2
    assert data["store_id"].nunique() == 2

    counts = data.groupby(
        "partition"
    ).size().to_dict()

    assert counts == {
        "TRAIN": 510,
        "VALIDATION": 108,
        "TEST": 112,
    }

    assert not data.duplicated(
        ["sku", "date"]
    ).any()

    assert (
        data["demand"]
        == data["observed_sales"]
    ).all()

    assert data["price_available"].all()

    assert quality["missing_prices"] == 0


def test_preparation_preserves_missing_prices(
    tmp_path,
):

    raw, output = make_raw_dataset(
        tmp_path,
        missing_prices=True,
    )

    data, quality = prepare_m5_dataset(
        raw,
        output,
        expected_stores=2,
    )

    assert len(data) == 730

    assert quality["missing_prices"] == 365

    assert data.loc[
        data["store_id"] == "CA_1",
        "price",
    ].isna().all()

    assert not data.loc[
        data["store_id"] == "CA_1",
        "price_available",
    ].any()


def test_preparation_rejects_modified_raw_file(
    tmp_path,
):

    raw, output = make_raw_dataset(tmp_path)

    with (
        raw / "sell_prices.csv"
    ).open("a") as file:

        file.write("\n")

    with pytest.raises(
        ValueError,
        match="integrity check failed",
    ):

        prepare_m5_dataset(
            raw,
            output,
            expected_stores=2,
        )


def test_preparation_rejects_invalid_calendar(
    tmp_path,
):

    raw, output = make_raw_dataset(
        tmp_path,
        invalid_calendar=True,
    )

    with pytest.raises(
        ValueError,
        match="Calendar dates must be consecutive",
    ):

        prepare_m5_dataset(
            raw,
            output,
            expected_stores=2,
        )


def test_preparation_rejects_duplicate_prices(
    tmp_path,
):

    raw, output = make_raw_dataset(
        tmp_path,
        duplicate_prices=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate weekly price",
    ):

        prepare_m5_dataset(
            raw,
            output,
            expected_stores=2,
        )


def test_preparation_rejects_negative_test_sales(
    tmp_path,
):

    raw, output = make_raw_dataset(
        tmp_path,
        negative_test_sales=True,
    )

    with pytest.raises(
        ValueError,
        match="non-negative integer",
    ):

        prepare_m5_dataset(
            raw,
            output,
            expected_stores=2,
        )


def test_preparation_rejects_altered_selection(
    tmp_path,
):

    raw, output = make_raw_dataset(tmp_path)

    path = (
        output / "m5_sampling_manifest.json"
    )

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    manifest["selected_series"][0]["id"] = (
        "ALTERED_SERIES"
    )

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Manifest selection differs",
    ):

        prepare_m5_dataset(
            raw,
            output,
            expected_stores=2,
        )


def test_preparation_records_output_checksum(
    tmp_path,
):

    raw, output = make_raw_dataset(tmp_path)

    _, quality = prepare_m5_dataset(
        raw,
        output,
        expected_stores=2,
    )

    dataset_path = (
        output / "retail_sales_sample.csv"
    )

    manifest_path = (
        output / "m5_preparation_manifest.json"
    )

    assert dataset_path.is_file()

    assert manifest_path.is_file()

    assert (
        quality["prepared_dataset_sha256"]
        == calculate_sha256(dataset_path)
    )

    stored = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert stored == quality