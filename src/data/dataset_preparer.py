from __future__ import annotations

from pathlib import Path

from src.data.loader import load_csv
from src.data.preprocessing import preprocess_retail_data
from src.data.retail_dataset import RetailDataset


class DatasetPreparer:
    """
    Prepare raw retail CSV files for downstream agent consumption.

    Responsibilities:
    - Load the raw CSV file.
    - Apply the standard preprocessing pipeline.
    - Return a canonical RetailDataset object.
    """

    def prepare(
        self,
        file_path: str | Path,
        date_column: str | None = None,
    ) -> RetailDataset:
        """
        Load and preprocess a retail dataset.

        Parameters
        ----------
        file_path : str | Path
            Path to the raw CSV dataset.

        date_column : str | None
            Optional date column to parse.

        Returns
        -------
        RetailDataset
            Canonical processed retail dataset.
        """
        dataframe = load_csv(file_path)

        processed = preprocess_retail_data(
            dataframe,
            date_column=date_column,
        )

        return RetailDataset(processed)