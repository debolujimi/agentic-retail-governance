from __future__ import annotations

import pytest

from src.agents.coordination.state import SharedState


def test_shared_state_can_be_created():
    state = SharedState()

    assert isinstance(
        state,
        SharedState,
    )


def test_new_shared_state_is_empty():
    state = SharedState()

    assert state.is_empty is True
    assert state.size == 0


def test_state_can_store_value():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    assert state.get(
        "inventory:SKU-001",
    ) == {
        "stock": 20,
    }


def test_state_contains_key():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    assert state.contains(
        "inventory:SKU-001",
    ) is True


def test_state_does_not_contain_unknown_key():
    state = SharedState()

    assert state.contains(
        "inventory:UNKNOWN",
    ) is False


def test_get_unknown_key_returns_none():
    state = SharedState()

    assert state.get(
        "inventory:UNKNOWN",
    ) is None


def test_get_supports_default_value():
    state = SharedState()

    result = state.get(
        "inventory:UNKNOWN",
        default={"stock": 0},
    )

    assert result == {
        "stock": 0,
    }


def test_state_updates_existing_value():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    state.set(
        "inventory:SKU-001",
        {"stock": 10},
    )

    assert state.get(
        "inventory:SKU-001",
    ) == {
        "stock": 10,
    }


def test_state_size_counts_unique_keys():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    state.set(
        "inventory:SKU-002",
        {"stock": 30},
    )

    state.set(
        "inventory:SKU-001",
        {"stock": 10},
    )

    assert state.size == 2


def test_state_remove_returns_previous_value():
    state = SharedState()

    value = {
        "stock": 20,
    }

    state.set(
        "inventory:SKU-001",
        value,
    )

    removed = state.remove(
        "inventory:SKU-001",
    )

    assert removed == value
    assert state.contains(
        "inventory:SKU-001",
    ) is False
    assert state.size == 0


def test_remove_unknown_key_returns_none():
    state = SharedState()

    assert state.remove(
        "inventory:UNKNOWN",
    ) is None


def test_state_clear_removes_all_values():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    state.set(
        "inventory:SKU-002",
        {"stock": 30},
    )

    state.clear()

    assert state.is_empty is True
    assert state.size == 0


def test_state_snapshot_returns_current_state():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    state.set(
        "inventory:SKU-002",
        {"stock": 30},
    )

    snapshot = state.snapshot()

    assert snapshot == {
        "inventory:SKU-001": {"stock": 20},
        "inventory:SKU-002": {"stock": 30},
    }


def test_state_snapshot_is_independent():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    snapshot = state.snapshot()

    snapshot["inventory:SKU-001"]["stock"] = 999

    assert (
        state.get(
            "inventory:SKU-001",
        )["stock"]
        == 20
    )


def test_state_rejects_non_string_key_on_set():
    state = SharedState()

    with pytest.raises(
        TypeError,
        match="key must be a string",
    ):
        state.set(
            123,
            {"stock": 20},
        )


def test_state_rejects_empty_key_on_set():
    state = SharedState()

    with pytest.raises(
        ValueError,
        match="key cannot be empty",
    ):
        state.set(
            "",
            {"stock": 20},
        )


def test_state_rejects_whitespace_key_on_set():
    state = SharedState()

    with pytest.raises(
        ValueError,
        match="key cannot be empty",
    ):
        state.set(
            "   ",
            {"stock": 20},
        )


def test_state_rejects_non_string_key_on_get():
    state = SharedState()

    with pytest.raises(
        TypeError,
        match="key must be a string",
    ):
        state.get(
            123,
        )


def test_state_rejects_empty_key_on_get():
    state = SharedState()

    with pytest.raises(
        ValueError,
        match="key cannot be empty",
    ):
        state.get(
            "",
        )


def test_state_rejects_non_string_key_on_contains():
    state = SharedState()

    with pytest.raises(
        TypeError,
        match="key must be a string",
    ):
        state.contains(
            123,
        )


def test_state_rejects_empty_key_on_contains():
    state = SharedState()

    with pytest.raises(
        ValueError,
        match="key cannot be empty",
    ):
        state.contains(
            "",
        )


def test_state_rejects_non_string_key_on_remove():
    state = SharedState()

    with pytest.raises(
        TypeError,
        match="key must be a string",
    ):
        state.remove(
            123,
        )


def test_state_rejects_empty_key_on_remove():
    state = SharedState()

    with pytest.raises(
        ValueError,
        match="key cannot be empty",
    ):
        state.remove(
            "",
        )


def test_state_supports_none_as_value():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        None,
    )

    assert state.contains(
        "inventory:SKU-001",
    ) is True

    assert state.get(
        "inventory:SKU-001",
    ) is None


def test_state_preserves_complex_values():
    state = SharedState()

    value = {
        "sku": "SKU-001",
        "forecast": [10.0, 12.0, 14.0],
        "metadata": {
            "model": "naive",
            "confidence": 0.91,
        },
    }

    state.set(
        "forecast:SKU-001",
        value,
    )

    assert state.get(
        "forecast:SKU-001",
    ) == value


def test_state_snapshot_is_independent_of_future_updates():
    state = SharedState()

    state.set(
        "inventory:SKU-001",
        {"stock": 20},
    )

    snapshot = state.snapshot()

    state.set(
        "inventory:SKU-001",
        {"stock": 5},
    )

    assert snapshot == {
        "inventory:SKU-001": {"stock": 20},
    }


def test_state_is_deterministic():
    first = SharedState()
    second = SharedState()

    value = {
        "stock": 20,
        "forecast": 50,
    }

    first.set(
        "inventory:SKU-001",
        value,
    )

    second.set(
        "inventory:SKU-001",
        value,
    )

    assert first.snapshot() == second.snapshot()
    assert first.size == second.size
    assert first.is_empty == second.is_empty

