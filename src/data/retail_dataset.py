from __future__ import annotations

from dataclasses import dataclass

import pandas as pd # type: ignore


@dataclass
class RetailDataset:
    """
    Canonical in-memory representation of a retail dataset.

    The class provides a stable interface between the data layer
    and downstream AI agents/models.
    """

    data: pd.DataFrame

    def __len__(self) -> int:
        return len(self.data)

    @property
    def columns(self) -> list[str]:
        return list(self.data.columns)

    def head(self, n: int = 5) -> pd.DataFrame:
        return self.data.head(n)

    def copy(self) -> "RetailDataset":
        return RetailDataset(self.data.copy())

    def filter_rows(self, condition) -> "RetailDataset":
        return RetailDataset(self.data.loc[condition].copy())