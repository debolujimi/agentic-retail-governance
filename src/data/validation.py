from typing import Any


def validate_required_columns(
    columns: list[str],
    required_columns: list[str],
) -> list[str]:
    """
    Return required columns that are missing from a dataset.
    """

    return [
        column
        for column in required_columns
        if column not in columns
    ]


def validate_numeric_columns(
    data: dict[str, Any],
    numeric_columns: list[str],
) -> list[str]:
    """
    Identify numeric fields that cannot be interpreted as numbers.
    """

    errors: list[str] = []

    for column in numeric_columns:
        if column not in data:
            continue

        try:
            float(data[column])
        except (TypeError, ValueError):
            errors.append(
                f"Column '{column}' contains a non-numeric value."
            )

    return errors