from __future__ import annotations

import hashlib
import json
import re

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


IDENTIFIER_COLUMNS = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)

RAW_FILES = (
    "sales_train_validation.csv",
    "calendar.csv",
    "sell_prices.csv",
)

WINDOW_DAYS = 365
TRAIN_DAYS = 255
VALIDATION_DAYS = 54
TEST_DAYS = 56

SELECTION_SEED = 42
MIN_POSITIVE_TRAIN_DAYS = 28
EXPECTED_STORES = 10


@dataclass(frozen=True)
class M5Window:

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    @property
    def days(self) -> tuple[str, ...]:

        return (
            self.train
            + self.validation
            + self.test
        )


def define_window(
    columns,
) -> M5Window:
    """
    Select the final 365 consecutive available sales days.
    """

    day_numbers = sorted(
        int(column.split("_")[1])
        for column in columns
        if re.fullmatch(r"d_[0-9]+", str(column))
    )

    if len(day_numbers) < WINDOW_DAYS:

        raise ValueError(
            "At least 365 daily observations are required."
        )

    selected = day_numbers[-WINDOW_DAYS:]

    expected = list(
        range(
            selected[-1] - WINDOW_DAYS + 1,
            selected[-1] + 1,
        )
    )

    if selected != expected:

        raise ValueError(
            "The selected sales window is not consecutive."
        )

    days = tuple(
        f"d_{number}"
        for number in selected
    )

    validation_end = (
        TRAIN_DAYS + VALIDATION_DAYS
    )

    return M5Window(
        train=days[:TRAIN_DAYS],
        validation=days[TRAIN_DAYS:validation_end],
        test=days[validation_end:],
    )


def select_training_series(
    training_sales: pd.DataFrame,
    training_days: tuple[str, ...],
    seed: int = SELECTION_SEED,
    min_positive_days: int = MIN_POSITIVE_TRAIN_DAYS,
) -> pd.DataFrame:
    """
    Select one eligible product-store series per store.

    Eligibility depends exclusively on training sales.
    """

    required = (
        list(IDENTIFIER_COLUMNS)
        + list(training_days)
    )

    missing = [
        column
        for column in required
        if column not in training_sales.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if training_sales.empty:

        raise ValueError(
            "Training dataset cannot be empty."
        )

    if not 1 <= min_positive_days <= len(training_days):

        raise ValueError(
            "Invalid minimum positive-sales threshold."
        )

    identifiers = training_sales[
        list(IDENTIFIER_COLUMNS)
    ].copy()

    if identifiers.isna().any().any():

        raise ValueError(
            "Missing M5 identifier values."
        )

    if identifiers["id"].duplicated().any():

        raise ValueError(
            "Duplicate M5 series identifiers."
        )

    if identifiers.duplicated(
        ["item_id", "store_id"]
    ).any():

        raise ValueError(
            "Duplicate product-store combinations."
        )

    values = training_sales[
        list(training_days)
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
    ):

        raise ValueError(
            "Training sales must be finite and non-negative."
        )

    identifiers["training_positive_days"] = (
        values > 0
    ).sum(axis=1)

    identifiers["training_total_sales"] = (
        values.sum(axis=1)
    )

    eligible = identifiers[
        identifiers["training_positive_days"]
        >= min_positive_days
    ]

    stores = sorted(
        identifiers["store_id"].unique()
    )

    rng = np.random.default_rng(seed)

    selected = []

    for store in stores:

        candidates = eligible[
            eligible["store_id"] == store
        ].sort_values("id")

        if candidates.empty:

            raise ValueError(
                f"No eligible series for store {store}."
            )

        index = int(
            rng.integers(len(candidates))
        )

        selected.append(
            candidates.iloc[[index]]
        )

    return pd.concat(
        selected,
        ignore_index=True,
    )


def load_training_selection(
    sales_path: str | Path,
    seed: int = SELECTION_SEED,
    min_positive_days: int = MIN_POSITIVE_TRAIN_DAYS,
) -> tuple[M5Window, pd.DataFrame]:
    """
    Read only identifiers and training-period sales.

    Validation and test sales are not loaded for selection.
    """

    sales_path = Path(sales_path)

    header = pd.read_csv(
        sales_path,
        nrows=0,
    )

    window = define_window(
        header.columns
    )

    training_sales = pd.read_csv(
        sales_path,
        usecols=(
            list(IDENTIFIER_COLUMNS)
            + list(window.train)
        ),
    )

    selected = select_training_series(
        training_sales=training_sales,
        training_days=window.train,
        seed=seed,
        min_positive_days=min_positive_days,
    )

    return window, selected


def calculate_sha256(
    file_path: str | Path,
) -> str:

    sha256 = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def create_sampling_manifest(
    raw_dir: str | Path,
    output_dir: str | Path,
    expected_stores: int = EXPECTED_STORES,
) -> dict:

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    raw_metadata = {}

    for filename in RAW_FILES:

        path = raw_dir / filename

        if not path.is_file():

            raise FileNotFoundError(path)

        raw_metadata[filename] = {
            "bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
        }

    window, selected = load_training_selection(
        raw_dir / "sales_train_validation.csv"
    )

    if len(selected) != expected_stores:

        raise ValueError(
            f"Expected {expected_stores} stores, "
            f"received {len(selected)}."
        )

    manifest = {
        "schema_version": 1,
        "dataset": "M5 Forecasting - Accuracy",
        "selection_seed": SELECTION_SEED,
        "selection_rule": (
            "One randomly selected eligible "
            "product-store series per store, "
            "using training observations only."
        ),
        "minimum_positive_training_days": (
            MIN_POSITIVE_TRAIN_DAYS
        ),
        "selected_series_count": len(selected),
        "raw_files": raw_metadata,
        "window": {
            "train": list(window.train),
            "validation": list(window.validation),
            "test": list(window.test),
        },
        "selected_series": selected.to_dict(
            orient="records"
        ),
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected.to_csv(
        output_dir / "selected_series.csv",
        index=False,
    )

    manifest_path = (
        output_dir / "m5_sampling_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return manifest


def main() -> None:

    output_dir = Path(
        "data/processed/m5"
    )

    manifest = create_sampling_manifest(
        raw_dir="data/raw/m5",
        output_dir=output_dir,
    )

    selected = pd.DataFrame(
        manifest["selected_series"]
    )

    print("=" * 70)
    print("PAPER 5 - M5 TRAINING-ONLY SAMPLING")
    print("=" * 70)

    print(
        "\nSelection seed:",
        manifest["selection_seed"],
    )

    print(
        "Selected series:",
        manifest["selected_series_count"],
    )

    print("\nSelected product-store series:")

    print(
        selected[
            [
                "id",
                "store_id",
                "cat_id",
                "training_positive_days",
            ]
        ].to_string(index=False)
    )

    print("\nRaw dataset checksums:")

    for filename, metadata in (
        manifest["raw_files"].items()
    ):

        print(
            f"{filename}: "
            f"{metadata['sha256']}"
        )

    print(
        "\nValidation and test sales were not used "
        "during selection."
    )

    print(
        f"\nOutput directory: {output_dir}"
    )


if __name__ == "__main__":
    main()