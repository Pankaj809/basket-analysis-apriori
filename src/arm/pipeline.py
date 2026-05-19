from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from .apriori_custom import apriori
from .data import load_product_list, load_sales1998, load_simplified_csv
from .mlxtend_wrapper import run_mlxtend
from .rules import Rule, generate_rules
from .types import DatasetInfo, Transactions
from .viz import plot_support_confidence, plot_top_rules_by_lift
from .report import write_report_md


def _rules_to_df(rules: list[Rule]) -> pd.DataFrame:
    rows = []
    for r in rules:
        rows.append(
            {
                "antecedents": str(set(r.antecedent)),
                "consequents": str(set(r.consequent)),
                "support": r.support,
                "confidence": r.confidence,
                "lift": r.lift,
                "leverage": r.leverage,
                "conviction": r.conviction,
            }
        )
    return pd.DataFrame(rows)


def _insights_from_top_rules(rules_df: pd.DataFrame) -> str:
    if rules_df.empty:
        return "No strong rules were found under the chosen thresholds. Consider lowering min_support or min_confidence."
    top = rules_df.sort_values("lift", ascending=False).head(3)
    bullets = []
    for _, row in top.iterrows():
        bullets.append(
            f"- Customers who buy **{row['antecedents']}** also tend to buy **{row['consequents']}** "
            f"(lift={row['lift']:.2f}, confidence={row['confidence']:.2f})."
        )
    return "\n".join(bullets)


def load_dataset(name: str, base_dir: Path) -> Tuple[Transactions, DatasetInfo]:
    if name == "simplified":
        return load_simplified_csv(base_dir / "DataSet-simplified.csv")
    if name == "sales1998":
        product_map = load_product_list(base_dir / "productList.txt")
        return load_sales1998(base_dir / "Sales1998.txt", product_map=product_map)
    raise ValueError(f"Unknown dataset: {name}")


def run_pipeline(
    dataset: str,
    base_dir: Path,
    out_dir: Path,
    min_support: float,
    min_confidence: float,
    max_len: Optional[int] = None,
    compare_mlxtend: bool = True,
) -> Path:
    """Run full analysis pipeline and return path to report."""

    transactions, info = load_dataset(dataset, base_dir)

    custom_res = apriori(transactions, min_support=min_support, max_len=max_len)
    rules = generate_rules(custom_res.frequent_itemsets, min_confidence=min_confidence)
    rules_df = _rules_to_df(rules)

    ml_runtime: Optional[float] = None
    if compare_mlxtend:
        try:
            ml_res = run_mlxtend(transactions, min_support=min_support, min_confidence=min_confidence)
            ml_runtime = ml_res.runtime_seconds
        except Exception:
            # If mlxtend fails (rare, but possible on extreme sizes), still produce custom outputs
            ml_runtime = None

    tag = f"{dataset}_s{min_support}_c{min_confidence}".replace(".", "p")
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_csv = out_dir / f"rules_{tag}.csv"
    rules_df.to_csv(rules_csv, index=False)

    plot_support_confidence(
        rules_df,
        out_dir / f"support_vs_confidence_{tag}.png",
        title=f"Support vs Confidence ({dataset})",
    )
    plot_top_rules_by_lift(
        rules_df,
        out_dir / f"top_rules_by_lift_{tag}.png",
        title=f"Top Rules by Lift ({dataset})",
        top_n=10,
    )

    report_path = out_dir / f"report_{tag}.md"
    write_report_md(
        out_path=report_path,
        dataset_info=info,
        min_support=min_support,
        min_confidence=min_confidence,
        custom_runtime_s=custom_res.runtime_seconds,
        mlxtend_runtime_s=ml_runtime,
        rules_df=rules_df,
        frequent_itemsets=custom_res.frequent_itemsets,
        business_insights=_insights_from_top_rules(rules_df),
    )

    return report_path
