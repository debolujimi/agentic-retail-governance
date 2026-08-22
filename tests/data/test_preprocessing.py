import pandas as pd # type: ignore
import pytest

from src.data.preprocessing import (
    parse_date_column,
    preprocess_retail_data,
    remove_empty_rows,
    standardise_column_names,
)


def test_standardise_column_names():
    df = pd.DataFrame(
        columns=[
            "Product ID",
            "Sale-Date",
            "Store Name",
        ]
    )

    result = standardise_column_names(df)

    assert list(result.columns) == [
        "product_id",
        "sale_date",
        "store_name",
    ]


def test_parse_date_column():
    df = pd.DataFrame(
        {
            "date": [
                "2026-01-01",
                "2026-01-02",
            ]
        }
    )

    result = parse_date_column(df, "date")

    assert pd.api.types.is_datetime64_any_dtype(result["date"])


def test_parse_date_missing_column():
    df = pd.DataFrame({"date": ["2026-01-01"]})

    with pytest.raises(KeyError):
        parse_date_column(df, "missing")


def test_remove_empty_rows():
    df = pd.DataFrame(
        {
            "sales": [10, None, 20],
            "product": ["A", None, "B"],
        }
    )

    result = remove_empty_rows(df)

    assert len(result) == 2
def test_preprocess_retail_data():
    df = pd.DataFrame(
        {
            "Product ID": ["A", "B", None],
            "Sale-Date": [
                "2026-01-01",
                "2026-01-02",
                None,
            ],
            "Sales": [10, 20, None],
        }
    )

    result = preprocess_retail_data(
        df,
        date_column="Sale-Date",
    )

    assert list(result.columns) == [
        "product_id",
        "sale_date",
        "sales",
    ]

    assert pd.api.types.is_datetime64_any_dtype(
        result["sale_date"]
    )

    assert len(result) == 2


def test_preprocess_retail_data_without_date():
    df = pd.DataFrame(
        {
            "Product ID": ["A", "B"],
            "Sales": [10, 20],
        }
    )

    result = preprocess_retail_data(df)

    assert list(result.columns) == [
        "product_id",
        "sales",
    ]

    assert len(result) == 2   