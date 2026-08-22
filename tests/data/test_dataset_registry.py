from src.data.dataset_registry import DatasetRegistry


def test_registry_loads_datasets():
    registry = DatasetRegistry()

    assert registry.names() == ["m5", "favorita", "rossmann"]


def test_m5_is_primary_dataset():
    registry = DatasetRegistry()

    assert registry.has("m5")
    assert registry.role("m5") == "primary"


def test_m5_supports_demand_forecasting():
    registry = DatasetRegistry()

    assert "demand_forecasting" in registry.tasks("m5")