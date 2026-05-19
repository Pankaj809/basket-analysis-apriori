# Association Rule Mining (Apriori) — ML Assignment

This project implements the Apriori algorithm (Agrawal, Imieliński, Swami, 1996) **from scratch**, generates strong association rules, compares runtime/results with **mlxtend**, and produces:

- `rules_*.csv` (all rules + metrics)
- `support_vs_confidence_*.png` (scatter)
- `top_rules_by_lift_*.png` (bar chart)
- `report_*.md` (summary report)

## Datasets (already in this folder)
- `DataSet-simplified.csv` — comma-separated item names per transaction
- `Sales1998.txt` — space-separated numeric product IDs per transaction
- `productList.txt` — mapping of product ID -> product name

## Setup (macOS / zsh)
Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run end-to-end
Run the pipeline for all datasets:

```bash
python -m arm.cli --run-all --min-support 0.02 --min-confidence 0.3
```

Or run one dataset:

```bash
python -m arm.cli --dataset simplified --min-support 0.02 --min-confidence 0.3
python -m arm.cli --dataset sales1998 --min-support 0.005 --min-confidence 0.2
```

Outputs go to `./outputs/`.

## Notes
- The custom implementation follows the paper: join step + prune step using the Apriori property.
- `mlxtend` is used **only** for comparison.
