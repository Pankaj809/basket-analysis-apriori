from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from .types import Itemset, Transactions


@dataclass(frozen=True)
class MlxtendResult:
    frequent_itemsets: Dict[Itemset, float]
    rules_df: pd.DataFrame
    runtime_seconds: float


def transactions_to_onehot(transactions: Transactions) -> pd.DataFrame:
    """Convert transactions to one-hot encoded DataFrame for mlxtend."""
    items = sorted({i for t in transactions for i in t})
    data = []
    for t in transactions:
        row = {item: (item in t) for item in items}
        data.append(row)
    return pd.DataFrame(data, columns=items).astype(bool)


def run_mlxtend(
    transactions: Transactions,
    min_support: float,
    min_confidence: float,
) -> MlxtendResult:
    """Run mlxtend apriori + association_rules for comparison."""
    from mlxtend.frequent_patterns import apriori as ml_apriori
    from mlxtend.frequent_patterns import association_rules

    start = time.perf_counter()
    onehot = transactions_to_onehot(transactions)
    fi = ml_apriori(onehot, min_support=min_support, use_colnames=True)
    rules = association_rules(fi, metric="confidence", min_threshold=min_confidence)
    runtime = time.perf_counter() - start

    frequent: Dict[Itemset, float] = {}
    for _, row in fi.iterrows():
        frequent[frozenset(row["itemsets"])] = float(row["support"])

    return MlxtendResult(frequent_itemsets=frequent, rules_df=rules, runtime_seconds=runtime)
