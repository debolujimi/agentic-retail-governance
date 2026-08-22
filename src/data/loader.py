from pathlib import Path

import pandas as pd


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Parameters
    ----------
    file_path : str | Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    ValueError
        If the supplied file is not a CSV file.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(file_path)

    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"Expected a CSV file, but received: {path.name}"
        )

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    return pd.read_csv(path)