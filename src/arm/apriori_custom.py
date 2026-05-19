from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .types import Item, Itemset, Transaction, Transactions


@dataclass(frozen=True)
class FrequentItemsetResult:
    """Output of Apriori frequent itemset mining."""

    frequent_itemsets: Dict[Itemset, float]
    runtime_seconds: float


def _support_counts(transactions: Transactions, candidates: Iterable[Itemset]) -> Dict[Itemset, int]:
    """Count candidate occurrences in transactions.

    Note:
        A naive implementation checks every candidate against every transaction.
        For large datasets (e.g., Sales1998 with 34k transactions), this becomes
        expensive. Here we preserve the *same* semantics but reduce checks by
        indexing candidates by a "pivot" item.
    """

    cand_list = list(candidates)
    counts: Dict[Itemset, int] = {c: 0 for c in cand_list}
    if not cand_list:
        return counts

    # Index candidates by their (deterministic) smallest item. This avoids
    # checking candidates that cannot possibly be subsets of a transaction.
    index: Dict[Item, List[Itemset]] = {}
    for c in cand_list:
        pivot = min(c)
        index.setdefault(pivot, []).append(c)

    for t in transactions:
        # Only candidates whose pivot item is in the transaction can match.
        for item in t:
            for c in index.get(item, []):
                if c.issubset(t):
                    counts[c] += 1
    return counts


def _join_step(Lk: List[Itemset], k: int) -> Set[Itemset]:
    """Apriori-gen join step (paper): self-join L_{k-1} to form C_k."""
    candidates: Set[Itemset] = set()
    Lk_sorted = sorted([tuple(sorted(s)) for s in Lk])
    n = len(Lk_sorted)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = Lk_sorted[i], Lk_sorted[j]
            # join if first k-2 items are identical
            if a[: k - 2] != b[: k - 2]:
                break
            merged = tuple(sorted(set(a).union(b)))
            if len(merged) == k:
                candidates.add(frozenset(merged))
    return candidates


def _prune_step(Ck: Set[Itemset], L_prev: Set[Itemset], k: int) -> Set[Itemset]:
    """Prune step (paper): remove candidates with any (k-1)-subset not in L_{k-1}."""
    pruned: Set[Itemset] = set()
    for c in Ck:
        all_subsets_frequent = True
        for subset in combinations(sorted(c), k - 1):
            if frozenset(subset) not in L_prev:
                all_subsets_frequent = False
                break
        if all_subsets_frequent:
            pruned.add(c)
    return pruned


def apriori(
    transactions: Transactions,
    min_support: float,
    max_len: Optional[int] = None,
) -> FrequentItemsetResult:
    """Mine frequent itemsets using the Apriori algorithm (Agrawal et al., 1996).

    This implements the exact loop from the paper:
    - Find frequent 1-itemsets L1
    - For k=2.. while L_{k-1} not empty:
        - Ck = apriori-gen(L_{k-1})  (join + prune using Apriori property)
        - Scan database to count supports of candidates in Ck
        - Lk = candidates with support >= minsup

    Args:
        transactions: List of transactions, each a frozenset of items.
        min_support: Minimum support in [0,1]. Support is fraction of transactions.
        max_len: Optional maximum itemset size.

    Returns:
        FrequentItemsetResult with support values for all frequent itemsets.
    """
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1]")
    if not transactions:
        return FrequentItemsetResult(frequent_itemsets={}, runtime_seconds=0.0)

    start = time.perf_counter()
    n_tx = len(transactions)

    # L1
    item_counts: Dict[Item, int] = {}
    for t in transactions:
        for item in t:
            item_counts[item] = item_counts.get(item, 0) + 1

    L1 = {frozenset([i]) for i, c in item_counts.items() if c / n_tx >= min_support}
    frequent: Dict[Itemset, float] = {frozenset([i]): item_counts[i] / n_tx for i in item_counts if frozenset([i]) in L1}

    L_prev_set = L1
    k = 2
    while L_prev_set:
        if max_len is not None and k > max_len:
            break

        L_prev_list = sorted(L_prev_set, key=lambda s: tuple(sorted(s)))
        Ck = _join_step(L_prev_list, k)
        Ck = _prune_step(Ck, L_prev_set, k)
        if not Ck:
            break

        counts = _support_counts(transactions, Ck)
        Lk = {c for c, cnt in counts.items() if cnt / n_tx >= min_support}
        for c in Lk:
            frequent[c] = counts[c] / n_tx

        L_prev_set = Lk
        k += 1

    runtime = time.perf_counter() - start
    return FrequentItemsetResult(frequent_itemsets=frequent, runtime_seconds=runtime)
