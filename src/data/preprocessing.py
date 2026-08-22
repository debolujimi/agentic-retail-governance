from __future__ import annotations

import pandas as pd # type: ignore


def standardise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise column names for consistent downstream processing.
    """
    result = df.copy()

    result.columns = (
        result.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    return result


def parse_date_column(
    df: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    """
    Convert a specified column to pandas datetime.
    """
    result = df.copy()

    if column not in result.columns:
        raise KeyError(f"Column not found: {column}")

    result[column] = pd.to_datetime(
        result[column],
        errors="coerce",
    )

    return result


def remove_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows that contain no values at all.
    """
    return df.dropna(how="all").reset_index(drop=True)

def preprocess_retail_data(
    df: pd.DataFrame,
    date_column: str | None = None,
) -> pd.DataFrame:
    """
    Apply the standard preprocessing pipeline to a retail dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw retail dataset.

    date_column : str | None
        Optional date column to parse after column-name standardisation.

    Returns
    -------
    pd.DataFrame
        Preprocessed retail dataset.
    """
    result = standardise_column_names(df)

    result = remove_empty_rows(result)

    if date_column is not None:
        normalised_date_column = (
            date_column.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        result = parse_date_column(
            result,
            normalised_date_column,
        )

    return result