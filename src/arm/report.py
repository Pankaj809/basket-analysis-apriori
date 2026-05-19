from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .types import DatasetInfo
from .types import Itemset


def write_report_md(
    out_path: Path,
    dataset_info: DatasetInfo,
    min_support: float,
    min_confidence: float,
    custom_runtime_s: float,
    mlxtend_runtime_s: Optional[float],
    rules_df: pd.DataFrame,
    frequent_itemsets: Dict[Itemset, float],
    business_insights: str,
) -> None:
    """Write a submission-ready markdown report.

    The target is a short report (roughly 5–10 pages when printed to PDF)
    matching the course requirements and clearly connecting the implementation
    to the classic Apriori paper (Agrawal et al., 1996).
    """
    top10 = rules_df.sort_values("lift", ascending=False).head(10) if not rules_df.empty else rules_df

    # Filenames used by the pipeline for the current run (keep in sync with pipeline tag).
    tag = f"{dataset_info.name}_s{min_support}_c{min_confidence}".replace(".", "p")
    fig_scatter = f"support_vs_confidence_{tag}.png"
    fig_toplift = f"top_rules_by_lift_{tag}.png"

    lines = []
    lines.append(f"# Basket Analysis (Association Rule Mining) — {dataset_info.name}\n")
    lines.append("**Student:** Pankaj Adhikari  ")
    lines.append("**University:** Nankai University  ")
    lines.append("**Student ID:** 2120256037\n")

    lines.append("## Abstract\n")
    lines.append(
        "This report studies basket analysis using the Apriori algorithm for association rule mining. "
        "Using the Sales1998 transaction dataset, we implement Apriori from scratch following the classic 1996 paper "
        "(Agrawal, Imieliński, Swami), mine frequent itemsets under a minimum support threshold, and attempt to derive "
        "strong association rules under a minimum confidence threshold. We also discuss the practical challenges caused "
        "by data sparsity and the candidate-generation cost of Apriori.\n"
    )

    lines.append("\n## 1. Introduction\n")
    lines.append(
        "Basket analysis discovers which products tend to appear together in customer transactions. "
        "This report implements the classic **Apriori** algorithm from the 1996 paper *Fast Discovery of Association Rules* "
        "(Agrawal, Imieliński, Swami) and applies it to the provided dataset(s). "
        "The goal is to mine frequent itemsets and then generate strong association rules under user-defined thresholds.\n"
    )

    lines.append("\n## 2. Problem setting and definitions (1996 paper)\n")
    lines.append(
        "We are given a database of transactions, where each transaction is a set of items purchased together. "
        "The objective is to discover **association rules** of the form $X \\rightarrow Y$ where $X$ and $Y$ are disjoint itemsets. "
        "Such a rule is considered interesting if it satisfies constraints on **support** and **confidence**.\n"
    )

    lines.append("\nKey definitions:\n")
    lines.append(
        "- **Support** of an itemset $I$: fraction of transactions containing $I$.\n"
        "- **Confidence** of a rule $X \\rightarrow Y$: $support(X \\cup Y) / support(X)$.\n"
        "- A rule is **strong** if its support and confidence meet user-specified thresholds.\n"
    )

    lines.append("\n## 3. Dataset and preprocessing\n")
    lines.append(f"- Transactions: **{dataset_info.num_transactions}**\n")
    lines.append(f"- Unique items: **{dataset_info.num_unique_items}**\n")

    lines.append("\n### Sparsity note (important for Sales1998)\n")
    lines.append(
        "In the Sales1998 dataset, the number of unique products is large and transactions are diverse. "
        "This makes the dataset **sparse**: even if individual items are frequent, *pairs* of items may not reach "
        "a practical minimum support threshold. As a result, it is possible to observe many frequent 1-itemsets but "
        "very few (or zero) frequent 2-itemsets under moderate support thresholds. "
        "This behavior is consistent with the well-known limitations of Apriori (candidate explosion vs. sparsity).\n"
    )

    lines.append("\n### 3.1 Data preprocessing\n")
    lines.append(
        "- Each line in `Sales1998.txt` is treated as one transaction.\n"
        "- Items are product IDs separated by spaces; they are mapped to readable names using `productList.txt`.\n"
        "- Duplicate items within a transaction are removed (set semantics).\n"
        "- Empty/invalid lines are skipped.\n"
    )

    lines.append("\n## 4. Experimental settings (thresholds)\n")
    lines.append(f"- min_support = {min_support}\n")
    lines.append(f"- min_confidence = {min_confidence}\n")

    lines.append("\n### 4.1 How thresholds influence results\n")
    lines.append(
        "Lowering min_support increases the number of candidates and can quickly increase runtime/memory. "
        "In sparse retail datasets, frequent pairs may be extremely rare; therefore, a support threshold that is "
        "reasonable for single items can still be too high for pairs.\n"
    )

    lines.append("\n## 5. Methodology: Apriori frequent itemset mining\n")
    lines.append(
        "Apriori relies on the **Apriori property**: if an itemset is frequent, then all of its non-empty subsets must also be frequent. "
        "The implementation follows the same high-level steps as the paper:\n\n"
        "1. **Find $L_1$**: count each individual item and keep those with support ≥ min_support.\n"
        "2. For $k = 2, 3, ...$ while $L_{k-1}$ is non-empty:\n"
        "   - **Join step** (*apriori-gen*): self-join $L_{k-1}$ to create candidate itemsets $C_k$.\n"
        "   - **Prune step**: remove any candidate in $C_k$ if **any** of its $(k-1)$-subsets is not in $L_{k-1}$.\n"
        "   - **Support counting**: scan the transaction database and count candidate supports.\n"
        "   - Keep candidates with support ≥ min_support as the next frequent set $L_k$.\n\n"
        "After frequent itemsets are obtained, we generate association rules of the form $A \\rightarrow B$ "
        "where $A \\cup B$ is a frequent itemset and $A \\cap B = \\emptyset$. "
        "A rule is considered **strong** if its confidence ≥ min_confidence.\n"
    )

    lines.append("\n### 4.1 Candidate generation details (join + prune)\n")
    lines.append(
        "The key contribution of Apriori is reducing the search space using the Apriori property. "
        "In the **join step**, two frequent $(k-1)$-itemsets that share the first $(k-2)$ items are joined to form a $k$-itemset candidate. "
        "In the **prune step**, a candidate is removed if any of its $(k-1)$-subsets is not in $L_{k-1}$. "
        "This guarantees we never count candidates that cannot be frequent.\n"
    )

    lines.append("\n## 6. Rule generation and interestingness metrics\n")
    lines.append(
        "For each rule $A \\rightarrow B$ we compute:\n\n"
        "- **Support**: $support(A \\cup B)$\n"
        "- **Confidence**: $confidence(A \\rightarrow B) = support(A \\cup B) / support(A)$\n"
        "- **Lift**: $lift(A \\rightarrow B) = confidence(A \\rightarrow B) / support(B)$\n"
        "- **Leverage**: $leverage(A \\rightarrow B) = support(A \\cup B) - support(A)\\,support(B)$\n"
        "- **Conviction**: $conviction(A \\rightarrow B) = (1 - support(B)) / (1 - confidence(A \\rightarrow B))$\n\n"
        "Lift above 1 generally indicates a positive association beyond chance, while leverage measures absolute deviation from independence.\n"
    )

    lines.append("\n## 7. Performance comparison (custom vs mlxtend)\n")
    lines.append(f"- Custom Apriori runtime: **{custom_runtime_s:.4f}s**\n")
    if mlxtend_runtime_s is not None:
        lines.append(f"- mlxtend runtime (apriori + rules): **{mlxtend_runtime_s:.4f}s**\n")
    else:
        lines.append("- mlxtend runtime: *(not available / disabled)*\n")

    lines.append("\n### 6.1 Discussion\n")
    lines.append(
        "The custom implementation is written for clarity and alignment with the paper; `mlxtend` is used only as a reference implementation. "
        "On large datasets, both implementations can be sensitive to support thresholds because the number of candidates grows rapidly.\n"
    )

    # Provide either rules (if they exist) or a strong substitute: frequent items summary.
    if not top10.empty:
        lines.append("\n## 8. Results: top association rules\n")
        view = top10[["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]].copy()
        lines.append(view.to_markdown(index=False))
        lines.append("\n")

        lines.append("\n### 8.1 Interpretation (business insights)\n")
        lines.append(business_insights.strip() + "\n")
    else:
        lines.append("\n## 8. Results: frequent itemsets and sparsity analysis\n")
        lines.append(
            "Under the selected thresholds, no association rules satisfied the confidence requirement. "
            "However, Apriori still identifies frequent **single items** (1-itemsets). "
            "This highlights the sparsity of higher-order co-occurrences in the dataset.\n"
        )

        singles = [
            {"item": next(iter(k)), "support": v}
            for k, v in frequent_itemsets.items()
            if len(k) == 1
        ]
        df_singles = pd.DataFrame(singles).sort_values("support", ascending=False).head(20)
        if not df_singles.empty:
            lines.append("\n### 8.1 Top-20 frequent items (by support)\n")
            lines.append(df_singles.to_markdown(index=False))
            lines.append("\n")

        lines.append("\n### 8.2 Why rules may be absent (explanation)\n")
        lines.append(
            "A strong rule needs both (i) a frequent joint occurrence of items and (ii) a high conditional probability. "
            "In Sales1998, the number of unique items is high and baskets are diverse, so specific pairs rarely repeat frequently enough to pass "
            "a minimum support threshold that is still computationally feasible for Apriori.\n"
        )

    lines.append("\n## 9. Visualizations\n")
    lines.append(
        "Two figures are generated by the pipeline and saved under the `outputs/` folder. "
        "They are embedded below so they appear in the PDF when you print from the VS Code Markdown Preview.\n"
    )

    lines.append("\n### Figure 1 — Support vs Confidence (colored by Lift)\n")
    lines.append(f"![]({fig_scatter})\n")

    lines.append("\n### Figure 2 — Top rules by Lift\n")
    lines.append(f"![]({fig_toplift})\n")

    lines.append("\n## 10. Implementation notes (with code snippets)\n")
    lines.append(
        "Below is a simplified excerpt of the custom Apriori implementation showing how candidate generation follows the paper (join + prune).\n"
    )
    lines.append(
        "```python\n"
        "# join: L_{k-1} x L_{k-1} -> C_k\n"
        "candidates = _join_step(L_prev_list, k)\n"
        "# prune: remove candidates having any (k-1)-subset not in L_{k-1}\n"
        "candidates = _prune_step(candidates, L_prev_set, k)\n"
        "# count supports by scanning transactions\n"
        "counts = _support_counts(transactions, candidates)\n"
        "Lk = {c for c, cnt in counts.items() if cnt / n_tx >= min_support}\n"
        "```\n"
    )

    lines.append("\n## 11. Limitations of Apriori (discussion)\n")
    lines.append(
        "Apriori repeatedly scans the database and generates many candidates. "
        "When the number of unique items is large or support threshold is low, "
        "the candidate explosion makes it slow and memory-heavy. "
        "It also relies on binary presence/absence and ignores quantities and sequence.\n"
    )

    lines.append("\n### 11.1 Limitations specific to this dataset\n")
    lines.append(
        "Sales1998 contains many unique products and relatively diverse baskets. "
        "In such settings, the probability that two specific products co-occur frequently can be very low. "
        "Therefore, even if many individual products are frequent, strong pairwise rules may be scarce under practical thresholds.\n"
    )

    lines.append("\n## 12. Conclusion\n")
    lines.append(
        "This study demonstrates an end-to-end basket analysis workflow: preprocessing transactions, mining frequent itemsets with Apriori, "
        "generating strong association rules, and interpreting the most interesting patterns. "
        "Further improvements could include using FP-Growth for scalability, incorporating quantities, or modeling temporal sequences.\n"
    )

    lines.append("\n## References\n")
    lines.append(
        "- R. Agrawal, T. Imieliński, A. Swami. *Fast Discovery of Association Rules*. 1996.\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
