from typing import TypedDict


class RetailTransaction(TypedDict, total=False):
    """Canonical transaction representation."""

    transaction_id: str
    date: str
    store_id: str
    product_id: str
    customer_id: str

    quantity: float
    unit_price: float
    revenue: float

    promotion: bool
    discount: float


class RetailProduct(TypedDict, total=False):
    """Canonical product representation."""

    product_id: str
    product_name: str
    category: str
    unit_cost: float


class RetailInventory(TypedDict, total=False):
    """Canonical inventory representation."""

    store_id: str
    product_id: str

    stock_level: float
    reorder_point: float
    safety_stock: float
    lead_time_days: float


class RetailPrice(TypedDict, total=False):
    """Canonical pricing representation."""

    store_id: str
    product_id: str

    date: str
    price: float
    discount: float
    promotion: bool


class RetailCustomer(TypedDict, total=False):
    """Canonical customer representation."""

    customer_id: str

    first_purchase_date: str
    last_purchase_date: str

    transaction_count: int
    total_spend: float