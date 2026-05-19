from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Tuple

from .types import Itemset


@dataclass(frozen=True)
class Rule:
    antecedent: Itemset
    consequent: Itemset
    support: float
    confidence: float
    lift: float
    leverage: float
    conviction: float


def generate_rules(
    frequent_itemsets: Dict[Itemset, float],
    min_confidence: float,
) -> List[Rule]:
    """Generate strong association rules from frequent itemsets.

    For each frequent itemset $l$ with |l|>=2, generate all non-empty proper subsets $a$.
    Form rule $a -> (l \\ a)$ and compute:
    - support(l)
    - confidence = support(l) / support(a)
    - lift = confidence / support(consequent)
    - leverage = support(l) - support(a)*support(consequent)
    - conviction = (1 - support(consequent)) / (1 - confidence)

    Args:
        frequent_itemsets: Mapping itemset -> support.
        min_confidence: Minimum confidence in [0,1].

    Returns:
        List of rules meeting min_confidence.
    """
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence must be in (0,1]")

    rules: List[Rule] = []
    for itemset, supp_l in frequent_itemsets.items():
        if len(itemset) < 2:
            continue

        items = sorted(itemset)
        for r in range(1, len(items)):
            for antecedent_tuple in combinations(items, r):
                antecedent = frozenset(antecedent_tuple)
                consequent = frozenset(set(items) - set(antecedent_tuple))

                supp_a = frequent_itemsets.get(antecedent)
                supp_b = frequent_itemsets.get(consequent)
                if supp_a is None or supp_b is None:
                    # supports should exist if all subsets are frequent; keep safe anyway
                    continue

                conf = supp_l / supp_a if supp_a > 0 else 0.0
                if conf + 1e-12 < min_confidence:
                    continue

                lift = conf / supp_b if supp_b > 0 else math.inf
                leverage = supp_l - (supp_a * supp_b)
                if conf >= 1.0 - 1e-12:
                    conviction = math.inf
                else:
                    conviction = (1.0 - supp_b) / (1.0 - conf) if (1.0 - conf) > 0 else math.inf

                rules.append(
                    Rule(
                        antecedent=antecedent,
                        consequent=consequent,
                        support=supp_l,
                        confidence=conf,
                        lift=lift,
                        leverage=leverage,
                        conviction=conviction,
                    )
                )

    # Sort by lift desc then confidence desc
    rules.sort(key=lambda r: (r.lift, r.confidence, r.support), reverse=True)
    return rules
