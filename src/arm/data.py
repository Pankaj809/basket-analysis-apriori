from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .types import DatasetInfo, Item, Transaction, Transactions


def _clean_item(raw: str) -> Optional[str]:
    """Normalize an item string.

    Args:
        raw: Raw item token.

    Returns:
        Cleaned item string or None if empty.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # drop surrounding quotes
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s or None


def load_simplified_csv(path: Path) -> Tuple[Transactions, DatasetInfo]:
    """Load `DataSet-simplified.csv`.

    File format observed: each line is a transaction; items are comma-separated;
    may contain empty tokens.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    transactions: Transactions = []
    unique: Set[str] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip("\n\r")
            if not line:
                continue
            items = []
            for token in line.split(","):
                item = _clean_item(token)
                if item:
                    items.append(item)
            # de-duplicate items within transaction
            t = frozenset(dict.fromkeys(items))
            if not t:
                continue
            transactions.append(t)
            unique.update(t)

    info = DatasetInfo(
        name="simplified",
        num_transactions=len(transactions),
        num_unique_items=len(unique),
    )
    return transactions, info


_PRODUCT_LINE_RE = re.compile(r"^\s*(\d+)\s+\"(.*)\"\s*$")


def load_product_list(path: Path) -> Dict[str, str]:
    """Load `productList.txt` mapping product id -> name."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip("\n\r")
            if not line:
                continue
            m = _PRODUCT_LINE_RE.match(line)
            if not m:
                # Fallback: split first token as id
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    pid, name = parts
                    name = _clean_item(name) or ""
                    mapping[str(pid)] = name
                continue
            pid, name = m.group(1), m.group(2)
            mapping[str(pid)] = name.strip()
    return mapping


def load_sales1998(path: Path, product_map: Optional[Dict[str, str]] = None) -> Tuple[Transactions, DatasetInfo]:
    """Load `Sales1998.txt`.

    Observed format: each line is a transaction; tokens are space-separated numeric ids.

    Args:
        path: Path to `Sales1998.txt`.
        product_map: Optional mapping id -> human name. If provided, items are names;
            otherwise items are the numeric string ids.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    transactions: Transactions = []
    unique: Set[str] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip("\n\r")
            if not line:
                continue
            tokens = [t for t in line.split() if t]
            items: List[str] = []
            for tok in tokens:
                key = tok
                if product_map and key in product_map and product_map[key]:
                    items.append(product_map[key])
                else:
                    items.append(key)
            t = frozenset(dict.fromkeys(items))
            if not t:
                continue
            transactions.append(t)
            unique.update(t)

    info = DatasetInfo(
        name="sales1998",
        num_transactions=len(transactions),
        num_unique_items=len(unique),
    )
    return transactions, info
