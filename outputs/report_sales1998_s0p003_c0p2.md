# Basket Analysis (Association Rule Mining) — sales1998

**Student:** Pankaj Adhikari  
**University:** Nankai University  
**Student ID:** 2120256037

## Abstract

This report studies basket analysis using the Apriori algorithm for association rule mining. Using the Sales1998 transaction dataset, we implement Apriori from scratch following the classic 1996 paper (Agrawal, Imieliński, Swami), mine frequent itemsets under a minimum support threshold, and attempt to derive strong association rules under a minimum confidence threshold. We also discuss the practical challenges caused by data sparsity and the candidate-generation cost of Apriori.


## 1. Introduction

Basket analysis discovers which products tend to appear together in customer transactions. This report implements the classic **Apriori** algorithm from the 1996 paper *Fast Discovery of Association Rules* (Agrawal, Imieliński, Swami) and applies it to the provided dataset(s). The goal is to mine frequent itemsets and then generate strong association rules under user-defined thresholds.


## 2. Problem setting and definitions (1996 paper)

We are given a database of transactions, where each transaction is a set of items purchased together. The objective is to discover **association rules** of the form $X \rightarrow Y$ where $X$ and $Y$ are disjoint itemsets. Such a rule is considered interesting if it satisfies constraints on **support** and **confidence**.


Key definitions:

- **Support** of an itemset $I$: fraction of transactions containing $I$.
- **Confidence** of a rule $X \rightarrow Y$: $support(X \cup Y) / support(X)$.
- A rule is **strong** if its support and confidence meet user-specified thresholds.


## 3. Dataset and preprocessing

- Transactions: **34070**

- Unique items: **1559**


### Sparsity note (important for Sales1998)

In the Sales1998 dataset, the number of unique products is large and transactions are diverse. This makes the dataset **sparse**: even if individual items are frequent, *pairs* of items may not reach a practical minimum support threshold. As a result, it is possible to observe many frequent 1-itemsets but very few (or zero) frequent 2-itemsets under moderate support thresholds. This behavior is consistent with the well-known limitations of Apriori (candidate explosion vs. sparsity).


### 3.1 Data preprocessing

- Each line in `Sales1998.txt` is treated as one transaction.
- Items are product IDs separated by spaces; they are mapped to readable names using `productList.txt`.
- Duplicate items within a transaction are removed (set semantics).
- Empty/invalid lines are skipped.


## 4. Experimental settings (thresholds)

- min_support = 0.003

- min_confidence = 0.2


### 4.1 How thresholds influence results

Lowering min_support increases the number of candidates and can quickly increase runtime/memory. In sparse retail datasets, frequent pairs may be extremely rare; therefore, a support threshold that is reasonable for single items can still be too high for pairs.


## 5. Methodology: Apriori frequent itemset mining

Apriori relies on the **Apriori property**: if an itemset is frequent, then all of its non-empty subsets must also be frequent. The implementation follows the same high-level steps as the paper:

1. **Find $L_1$**: count each individual item and keep those with support ≥ min_support.
2. For $k = 2, 3, ...$ while $L_{k-1}$ is non-empty:
   - **Join step** (*apriori-gen*): self-join $L_{k-1}$ to create candidate itemsets $C_k$.
   - **Prune step**: remove any candidate in $C_k$ if **any** of its $(k-1)$-subsets is not in $L_{k-1}$.
   - **Support counting**: scan the transaction database and count candidate supports.
   - Keep candidates with support ≥ min_support as the next frequent set $L_k$.

After frequent itemsets are obtained, we generate association rules of the form $A \rightarrow B$ where $A \cup B$ is a frequent itemset and $A \cap B = \emptyset$. A rule is considered **strong** if its confidence ≥ min_confidence.


### 4.1 Candidate generation details (join + prune)

The key contribution of Apriori is reducing the search space using the Apriori property. In the **join step**, two frequent $(k-1)$-itemsets that share the first $(k-2)$ items are joined to form a $k$-itemset candidate. In the **prune step**, a candidate is removed if any of its $(k-1)$-subsets is not in $L_{k-1}$. This guarantees we never count candidates that cannot be frequent.


## 6. Rule generation and interestingness metrics

For each rule $A \rightarrow B$ we compute:

- **Support**: $support(A \cup B)$
- **Confidence**: $confidence(A \rightarrow B) = support(A \cup B) / support(A)$
- **Lift**: $lift(A \rightarrow B) = confidence(A \rightarrow B) / support(B)$
- **Leverage**: $leverage(A \rightarrow B) = support(A \cup B) - support(A)\,support(B)$
- **Conviction**: $conviction(A \rightarrow B) = (1 - support(B)) / (1 - confidence(A \rightarrow B))$

Lift above 1 generally indicates a positive association beyond chance, while leverage measures absolute deviation from independence.


## 7. Performance comparison (custom vs mlxtend)

- Custom Apriori runtime: **2.7355s**

- mlxtend runtime: *(not available / disabled)*


### 6.1 Discussion

The custom implementation is written for clarity and alignment with the paper; `mlxtend` is used only as a reference implementation. On large datasets, both implementations can be sensitive to support thresholds because the number of candidates grows rapidly.


## 8. Results: frequent itemsets and sparsity analysis

Under the selected thresholds, no association rules satisfied the confidence requirement. However, Apriori still identifies frequent **single items** (1-itemsets). This highlights the sparsity of higher-order co-occurrences in the dataset.


### 8.1 Top-20 frequent items (by support)

| item                         |    support |
|:-----------------------------|-----------:|
| Great English Muffins        | 0.00419724 |
| Carrington Ice Cream         | 0.00410919 |
| Nationeel Dried Apples       | 0.00405048 |
| Nationeel Fudge Brownies     | 0.00405048 |
| Ebony Mixed Nuts             | 0.00402113 |
| Excellent Orange Juice       | 0.00402113 |
| Booker String Cheese         | 0.00402113 |
| Steady Childrens Cold Remedy | 0.00399178 |
| Moms Roasted Chicken         | 0.00396243 |
| Great Pumpernickel Bread     | 0.00393308 |
| Super Chunky Peanut Butter   | 0.00393308 |
| Better Canned Tuna in Oil    | 0.00390373 |
| Nationeel Golden Raisins     | 0.00387438 |
| Gerolli Extra Lean Hamburger | 0.00387438 |
| Carlson Blueberry Yogurt     | 0.00384502 |
| Thresher Malted Milk Balls   | 0.00384502 |
| Ebony Red Delcious Apples    | 0.00384502 |
| Sunset Paper Towels          | 0.00381567 |
| Carrington Turkey TV Dinner  | 0.00381567 |
| Moms Potato Salad            | 0.00381567 |



### 8.2 Why rules may be absent (explanation)

A strong rule needs both (i) a frequent joint occurrence of items and (ii) a high conditional probability. In Sales1998, the number of unique items is high and baskets are diverse, so specific pairs rarely repeat frequently enough to pass a minimum support threshold that is still computationally feasible for Apriori.


## 9. Visualizations

Two figures are generated by the pipeline and saved under the `outputs/` folder. They are embedded below so they appear in the PDF when you print from the VS Code Markdown Preview.


### Figure 1 — Support vs Confidence (colored by Lift)

![](support_vs_confidence_sales1998_s0p003_c0p2.png)


### Figure 2 — Top rules by Lift

![](top_rules_by_lift_sales1998_s0p003_c0p2.png)


## 10. Implementation notes (with code snippets)

Below is a simplified excerpt of the custom Apriori implementation showing how candidate generation follows the paper (join + prune).

```python
# join: L_{k-1} x L_{k-1} -> C_k
candidates = _join_step(L_prev_list, k)
# prune: remove candidates having any (k-1)-subset not in L_{k-1}
candidates = _prune_step(candidates, L_prev_set, k)
# count supports by scanning transactions
counts = _support_counts(transactions, candidates)
Lk = {c for c, cnt in counts.items() if cnt / n_tx >= min_support}
```


## 11. Limitations of Apriori (discussion)

Apriori repeatedly scans the database and generates many candidates. When the number of unique items is large or support threshold is low, the candidate explosion makes it slow and memory-heavy. It also relies on binary presence/absence and ignores quantities and sequence.


### 11.1 Limitations specific to this dataset

Sales1998 contains many unique products and relatively diverse baskets. In such settings, the probability that two specific products co-occur frequently can be very low. Therefore, even if many individual products are frequent, strong pairwise rules may be scarce under practical thresholds.


## 12. Conclusion

This study demonstrates an end-to-end basket analysis workflow: preprocessing transactions, mining frequent itemsets with Apriori, generating strong association rules, and interpreting the most interesting patterns. Further improvements could include using FP-Growth for scalability, incorporating quantities, or modeling temporal sequences.


## References

- R. Agrawal, T. Imieliński, A. Swami. *Fast Discovery of Association Rules*. 1996.
