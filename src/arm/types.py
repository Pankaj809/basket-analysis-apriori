from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Sequence, Set

Item = str
Itemset = FrozenSet[Item]
Transaction = FrozenSet[Item]
Transactions = List[Transaction]


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    num_transactions: int
    num_unique_items: int
