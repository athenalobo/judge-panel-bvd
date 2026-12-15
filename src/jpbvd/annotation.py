"""Human annotation sheets: export, import, Cohen's kappa, adjudication.

Workflow (response level):
  1. ``export_sheet`` writes a blank sheet; give each annotator their own copy.
  2. Annotators independently fill ``label`` with 1 (grounded / supported) or 0.
  3. ``merge_two`` computes kappa and writes the disagreements to an
     adjudication sheet; a third pass fills ``label`` there.
  4. ``merge_two`` again (with the adjudication file) emits final labels:
     ``gold`` = agreed label or adjudicated label, ``ystar`` = mean of the two
     independent labels (the soft label used for the noise term).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import cohen_kappa


def export_sheet(rows: list[dict], cols: list[str], path: Path) -> None:
    df = pd.DataFrame(rows)[cols].copy()
    df["label"] = ""
    df["notes"] = ""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _read_labels(path: Path, allow_blank: bool = False) -> pd.Series:
    """Read a filled sheet; labels must be 0 or 1 (spreadsheets may save 1 as 1.0)."""
    df = pd.read_csv(path, dtype={"label": "string"})
    raw = df["label"].str.strip()
    if allow_blank:
        filled = raw.notna() & (raw != "")
        df, raw = df[filled], raw[filled]
    num = pd.to_numeric(raw, errors="coerce")
    bad = ~num.isin([0, 1])
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} rows have a label other than 0/1, "
                         f"e.g. item {df.loc[bad, 'item_id'].iloc[0]}")
    return pd.Series(num.astype(int).values, index=df["item_id"].values)


def merge_two(path_a: Path, path_b: Path, adjudication_path: Path,
              adjudication_out: Path | None = None) -> dict:
    a = _read_labels(path_a)
    b = _read_labels(path_b)
    if set(a.index) != set(b.index) or a.index.duplicated().any():
        raise ValueError("annotator sheets must contain the same, unique item_ids")
    b = b.loc[a.index]
    kappa = cohen_kappa(a.values, b.values)
    disagree = a.index[a.values != b.values]
    adj = {}
    if Path(adjudication_path).exists():
        adj = _read_labels(adjudication_path, allow_blank=True).to_dict()
    missing = [i for i in disagree if i not in adj]
    if missing and adjudication_out is not None and not Path(adjudication_out).exists():
        src = pd.read_csv(path_a)
        src = src[src["item_id"].isin(missing)].copy()
        src["label"] = ""
        src["notes"] = ""
        src.to_csv(adjudication_out, index=False)
    labels = []
    for i in a.index:
        gold = int(a[i]) if a[i] == b[i] else adj.get(i)
        labels.append({"item_id": i, "ann_a": int(a[i]), "ann_b": int(b[i]),
                       "gold": None if gold is None else int(gold),
                       "ystar": [1 - (a[i] + b[i]) / 2, (a[i] + b[i]) / 2]})
    return {"kappa": float(kappa), "n_items": int(len(a)),
            "n_agree": int(len(a) - len(disagree)), "n_disagree": int(len(disagree)),
            "n_unadjudicated": len(missing), "raw_agreement": float(np.mean(a.values == b.values)),
            "labels": labels}
