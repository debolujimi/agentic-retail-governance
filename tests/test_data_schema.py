from src.data.schema import (
    RetailInventory,
    RetailProduct,
    RetailTransaction,
)
from src.data.validation import validate_required_columns


def test_transaction_schema():
    transaction: RetailTransaction = {
        "transaction_id": "T001",
        "date": "2026-01-01",
        "store_id": "S001",
        "product_id": "P001",
        "quantity": 5,
        "unit_price": 100.0,
        "revenue": 500.0,
    }

    assert transaction["quantity"] == 5
    assert transaction["revenue"] == 500.0


def test_product_schema():
    product: RetailProduct = {
        "product_id": "P001",
        "product_name": "Example Product",
        "category": "General",
        "unit_cost": 60.0,
    }

    assert product["product_id"] == "P001"


def test_inventory_schema():
    inventory: RetailInventory = {
        "store_id": "S001",
        "product_id": "P001",
        "stock_level": 100,
        "reorder_point": 20,
        "safety_stock": 30,
        "lead_time_days": 5,
    }

    assert inventory["stock_level"] == 100


def test_required_columns():
    columns = [
        "date",
        "store_id",
        "product_id",
        "quantity",
    ]

    required = [
        "date",
        "store_id",
        "product_id",
        "quantity",
        "unit_price",
    ]

    missing = validate_required_columns(
        columns,
        required,
    )

    assert missing == ["unit_price"]