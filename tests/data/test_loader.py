import pandas as pd # type: ignore
import pytest

from src.data.loader import load_csv


def test_load_csv(tmp_path):
    csv_file = tmp_path / "retail.csv"

    pd.DataFrame(
        {
            "product": ["A", "B"],
            "sales": [10, 20],
        }
    ).to_csv(csv_file, index=False)

    result = load_csv(csv_file)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert list(result.columns) == ["product", "sales"]


def test_load_csv_missing_file():
    with pytest.raises(FileNotFoundError):
        load_csv("does_not_exist.csv")


def test_load_csv_wrong_extension(tmp_path):
    file_path = tmp_path / "retail.txt"
    file_path.write_text("test")

    with pytest.raises(ValueError):
        load_csv(file_path)