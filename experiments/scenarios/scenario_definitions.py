from __future__ import annotations


SCENARIOS = {
    "NORMAL_DEMAND": {
        "demand_multiplier": 1.0,
        "stock_multiplier": 1.0,
    },
    "DEMAND_SPIKE": {
        "demand_multiplier": 1.5,
        "stock_multiplier": 1.0,
    },
    "DEMAND_DROP": {
        "demand_multiplier": 0.6,
        "stock_multiplier": 1.0,
    },
    "STOCK_SHORTAGE": {
        "demand_multiplier": 1.0,
        "stock_multiplier": 0.5,
    },
    "SEVERE_SHORTAGE": {
        "demand_multiplier": 1.5,
        "stock_multiplier": 0.4,
    },
}