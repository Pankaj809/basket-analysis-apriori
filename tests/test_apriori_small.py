from __future__ import annotations

from arm.apriori_custom import apriori
from arm.rules import generate_rules


def test_apriori_finds_simple_itemsets() -> None:
    transactions = [
        frozenset({"A", "B", "C"}),
        frozenset({"A", "B"}),
        frozenset({"A", "C"}),
        frozenset({"B", "C"}),
    ]
    res = apriori(transactions, min_support=0.5)
    fi = res.frequent_itemsets
    assert fi[frozenset({"A"})] == 0.75
    assert fi[frozenset({"B"})] == 0.75
    assert fi[frozenset({"C"})] == 0.75
    assert fi[frozenset({"A", "B"})] == 0.5
    assert frozenset({"A", "B", "C"}) not in fi


def test_rule_metrics() -> None:
    transactions = [
        frozenset({"A", "B"}),
        frozenset({"A", "B"}),
        frozenset({"A"}),
        frozenset({"B"}),
    ]
    res = apriori(transactions, min_support=0.25)
    rules = generate_rules(res.frequent_itemsets, min_confidence=0.5)
    # A -> B should exist with support 0.5 and confidence 0.5/0.75 = 0.666...
    rule = next(r for r in rules if r.antecedent == frozenset({"A"}) and r.consequent == frozenset({"B"}))
    assert abs(rule.support - 0.5) < 1e-9
    assert abs(rule.confidence - (0.5 / 0.75)) < 1e-9
