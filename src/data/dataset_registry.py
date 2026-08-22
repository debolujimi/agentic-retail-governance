from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_CONFIG = PROJECT_ROOT / "configs" / "datasets.yaml"


class DatasetRegistry:
    """Registry for the datasets used in the Agentic Retail experiments."""

    def __init__(self, config_path: Path = DATASETS_CONFIG) -> None:
        self.config_path = Path(config_path)
        self._config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        """Load dataset configuration from YAML."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Dataset configuration not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict) or "datasets" not in config:
            raise ValueError(
                "Invalid dataset configuration: missing 'datasets' section."
            )

        return config

    @property
    def datasets(self) -> dict[str, dict[str, Any]]:
        """Return all registered datasets."""
        return self._config["datasets"]

    def names(self) -> list[str]:
        """Return registered dataset identifiers."""
        return list(self.datasets.keys())

    def get(self, dataset_name: str) -> dict[str, Any]:
        """Return configuration for a specific dataset."""
        if dataset_name not in self.datasets:
            available = ", ".join(self.names())
            raise KeyError(
                f"Unknown dataset '{dataset_name}'. "
                f"Available datasets: {available}"
            )

        return self.datasets[dataset_name]

    def has(self, dataset_name: str) -> bool:
        """Check whether a dataset is registered."""
        return dataset_name in self.datasets

    def files(self, dataset_name: str) -> list[str]:
        """Return expected files for a dataset."""
        return self.get(dataset_name).get("files", [])

    def tasks(self, dataset_name: str) -> list[str]:
        """Return supported experimental tasks for a dataset."""
        return self.get(dataset_name).get("tasks", [])

    def role(self, dataset_name: str) -> str:
        """Return the experimental role of a dataset."""
        return self.get(dataset_name).get("role", "")

    def summary(self) -> dict[str, dict[str, Any]]:
        """Return a compact summary of the registered datasets."""
        return {
            name: {
                "name": config.get("name"),
                "role": config.get("role"),
                "domain": config.get("domain"),
                "tasks": config.get("tasks", []),
            }
            for name, config in self.datasets.items()
        }


if __name__ == "__main__":
    registry = DatasetRegistry()

    print("Agentic Retail Dataset Registry")
    print("=" * 40)

    for dataset_name, summary in registry.summary().items():
        print(f"\nDataset: {dataset_name}")
        print(f"Name   : {summary['name']}")
        print(f"Role   : {summary['role']}")
        print(f"Domain : {summary['domain']}")
        print(f"Tasks  : {', '.join(summary['tasks'])}")