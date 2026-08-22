from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DatasetPathResolver:
    """Resolve standard paths used by the retail experimental pipeline."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root)

    @property
    def data_root(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_root(self) -> Path:
        return self.data_root / "raw"

    @property
    def interim_root(self) -> Path:
        return self.data_root / "interim"

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed"

    @property
    def external_root(self) -> Path:
        return self.data_root / "external"

    @property
    def metadata_root(self) -> Path:
        return self.data_root / "metadata"

    def raw_dataset_dir(self, dataset_name: str) -> Path:
        """Return the raw-data directory for a dataset."""
        return self.raw_root / dataset_name

    def interim_dataset_dir(self, dataset_name: str) -> Path:
        """Return the interim-data directory for a dataset."""
        return self.interim_root / dataset_name

    def processed_dataset_dir(self, dataset_name: str) -> Path:
        """Return the processed-data directory for a dataset."""
        return self.processed_root / dataset_name

    def ensure_dataset_directories(self, dataset_name: str) -> dict[str, Path]:
        """Create the standard directories for a dataset."""
        directories = {
            "raw": self.raw_dataset_dir(dataset_name),
            "interim": self.interim_dataset_dir(dataset_name),
            "processed": self.processed_dataset_dir(dataset_name),
        }

        for directory in directories.values():
            directory.mkdir(parents=True, exist_ok=True)

        return directories


if __name__ == "__main__":
    resolver = DatasetPathResolver()

    print("Agentic Retail Dataset Path Resolver")
    print("=" * 40)

    print(f"Project root : {resolver.project_root}")
    print(f"Raw root     : {resolver.raw_root}")
    print(f"Interim root : {resolver.interim_root}")
    print(f"Processed    : {resolver.processed_root}")

    paths = resolver.ensure_dataset_directories("m5")

    print("\nM5 directories:")
    for name, path in paths.items():
        print(f"{name:<12}: {path}")