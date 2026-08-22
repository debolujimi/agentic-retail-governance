import json

from src.data.dataset_acquirer import (
    AcquisitionRecord,
    DatasetAcquirer,
)


def test_dataset_directory(tmp_path):
    acquirer = DatasetAcquirer(
        raw_root=tmp_path / "raw",
        metadata_root=tmp_path / "metadata",
    )

    path = acquirer.dataset_directory("m5")

    assert path == tmp_path / "raw" / "m5"


def test_register_dataset(tmp_path):
    acquirer = DatasetAcquirer(
        raw_root=tmp_path / "raw",
        metadata_root=tmp_path / "metadata",
    )

    record = acquirer.register_dataset(
        dataset_id="m5",
        dataset_name="M5 Forecasting - Accuracy",
        source="kaggle.com/competitions/m5-forecasting-accuracy",
        acquisition_method="manual",
    )

    assert isinstance(record, AcquisitionRecord)
    assert record.dataset_id == "m5"
    assert record.status == "registered"

    metadata_file = (
        tmp_path
        / "metadata"
        / "m5_acquisition.json"
    )

    assert metadata_file.exists()

    with metadata_file.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["dataset_id"] == "m5"
    assert metadata["dataset_name"] == "M5 Forecasting - Accuracy"


def test_sha256(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "agentic retail research",
        encoding="utf-8",
    )

    checksum = DatasetAcquirer.calculate_sha256(file_path)

    assert len(checksum) == 64
    assert all(
        character in "0123456789abcdef"
        for character in checksum
    )