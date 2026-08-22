from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


@dataclass
class AcquisitionRecord:
    """
    Records the provenance of an acquired dataset.

    This metadata is important for reproducibility and experimental
    traceability in the PhD research pipeline.
    """

    dataset_id: str
    dataset_name: str
    source: str
    acquisition_method: str
    acquired_at: str
    raw_directory: str
    status: str = "registered"

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "source": self.source,
            "acquisition_method": self.acquisition_method,
            "acquired_at": self.acquired_at,
            "raw_directory": self.raw_directory,
            "status": self.status,
        }


class DatasetAcquirer:
    """
    Handles dataset acquisition metadata and raw-data registration.

    Actual downloading is deliberately separated from metadata handling.
    This keeps acquisition reproducible and allows different acquisition
    mechanisms to be used later.
    """

    def __init__(
        self,
        raw_root: str | Path = "data/raw",
        metadata_root: str | Path = "data/metadata",
    ) -> None:
        self.raw_root = Path(raw_root)
        self.metadata_root = Path(metadata_root)

        self.raw_root.mkdir(parents=True, exist_ok=True)
        self.metadata_root.mkdir(parents=True, exist_ok=True)

    def dataset_directory(self, dataset_id: str) -> Path:
        """
        Return the raw-data directory for a dataset.
        """
        return self.raw_root / dataset_id

    def register_dataset(
        self,
        dataset_id: str,
        dataset_name: str,
        source: str,
        acquisition_method: str = "manual",
    ) -> AcquisitionRecord:
        """
        Register a dataset acquisition event.
        """

        raw_directory = self.dataset_directory(dataset_id)
        raw_directory.mkdir(parents=True, exist_ok=True)

        record = AcquisitionRecord(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            source=source,
            acquisition_method=acquisition_method,
            acquired_at=datetime.now(timezone.utc).isoformat(),
            raw_directory=str(raw_directory),
        )

        metadata_path = self.metadata_root / f"{dataset_id}_acquisition.json"

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(record.to_dict(), file, indent=2)

        return record

    @staticmethod
    def calculate_sha256(file_path: str | Path) -> str:
        """
        Calculate the SHA-256 checksum of a file.
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(path)

        sha256 = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        return sha256.hexdigest()