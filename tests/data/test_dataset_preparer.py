import pandas as pd

from src.data.dataset_preparer import DatasetPreparer
from src.data.retail_dataset import RetailDataset


def test_dataset_preparer_returns_retail_dataset(tmp_path):
    file_path = tmp_path / "retail.csv"

    dataframe = pd.DataFrame(
        {
            "Product ID": ["A", "B"],
            "Sale-Date": [
                "2026-01-01",
                "2026-01-02",
            ],
            "Sales": [10, 20],
        }
    )

    dataframe.to_csv(file_path, index=False)

    preparer = DatasetPreparer()

    result = preparer.prepare(
        file_path,
        date_column="Sale-Date",
    )

    assert isinstance(result, RetailDataset)
    assert len(result) == 2
    assert result.columns == [
        "product_id",
        "sale_date",
        "sales",
    ]

    assert pd.api.types.is_datetime64_any_dtype(
        result.data["sale_date"]
    )


def test_dataset_preparer_without_date_column(tmp_path):
    file_path = tmp_path / "retail.csv"

    dataframe = pd.DataFrame(
        {
            "Product ID": ["A", "B"],
            "Sales": [10, 20],
        }
    )

    dataframe.to_csv(file_path, index=False)

    preparer = DatasetPreparer()

    result = preparer.prepare(file_path)

    assert isinstance(result, RetailDataset)
    assert len(result) == 2
    assert result.columns == [
        "product_id",
        "sales",
    ]