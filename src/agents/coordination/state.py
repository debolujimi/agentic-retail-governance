from __future__ import annotations

from copy import deepcopy
from typing import Any


class SharedState:
    """
    Shared-state repository for the multi-agent coordination layer.

    SharedState provides a deterministic, in-memory mechanism through
    which agents and coordination services can exchange structured
    state.

    The class deliberately owns state-management concerns only. It
    does not contain business rules, agent logic, persistence logic,
    or external infrastructure dependencies.

    Values are deep-copied when stored and when returned so that callers
    cannot accidentally mutate the repository's internal state.
    """

    def __init__(self) -> None:
        """
        Initialise an empty shared-state repository.
        """

        self._state: dict[str, Any] = {}

    @property
    def size(self) -> int:
        """
        Return the number of keys currently stored.
        """

        return len(self._state)

    @property
    def is_empty(self) -> bool:
        """
        Return True when the shared state contains no values.
        """

        return not self._state

    def set(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Store or replace a value under a key.

        Parameters
        ----------
        key:
            String identifier for the shared state.

        value:
            Arbitrary state value.

        Raises
        ------
        TypeError
            If key is not a string.

        ValueError
            If key is empty or contains only whitespace.
        """

        self._validate_key(key)

        self._state[key] = deepcopy(value)

    def get(
        self,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Retrieve a value from shared state.

        Parameters
        ----------
        key:
            State identifier.

        default:
            Value returned when the key does not exist.

        Returns
        -------
        Any
            Stored value or the supplied default.
        """

        self._validate_key(key)

        if key not in self._state:
            return deepcopy(default)

        return deepcopy(
            self._state[key]
        )

    def contains(
        self,
        key: str,
    ) -> bool:
        """
        Determine whether a key exists in shared state.
        """

        self._validate_key(key)

        return key in self._state

    def remove(
        self,
        key: str,
    ) -> Any:
        """
        Remove and return a value from shared state.

        Returns None when the key does not exist.
        """

        self._validate_key(key)

        if key not in self._state:
            return None

        return deepcopy(
            self._state.pop(key)
        )

    def clear(self) -> None:
        """
        Remove all values from shared state.
        """

        self._state.clear()

    def snapshot(self) -> dict[str, Any]:
        """
        Return an independent copy of the complete shared state.

        The returned dictionary can therefore be safely inspected or
        modified without changing the repository's internal state.
        """

        return deepcopy(
            self._state
        )

    @staticmethod
    def _validate_key(
        key: str,
    ) -> None:
        """
        Validate a shared-state key.
        """

        if not isinstance(key, str):
            raise TypeError(
                "key must be a string."
            )

        if not key.strip():
            raise ValueError(
                "key cannot be empty."
            )
