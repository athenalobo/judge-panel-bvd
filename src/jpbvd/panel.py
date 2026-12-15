"""Panel decisions, dev-only panel selection, and dev->test evaluation."""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np

from .bootstrap import cluster_bootstrap
from .decomposition import bvd, combine
from .metrics import accuracy


def panel_decision(logq_canon: np.ndarray, members: Sequence[int]) -> np.ndarray:
    """Deployed panel verdict: argmax of the normalized geometric mean of the
    members' distributions under their canonical prompt (one call per judge).
    ``logq_canon``: (M, N, K).  Returns (N,) class indices."""
    return np.argmax(combine(logq_canon[list(members)]), axis=-1)


def select_panel(logq_draws: np.ndarray, logq_canon: np.ndarray, ystar: np.ndarray,
                 gold: np.ndarray, k: int, criterion: str = "bvd") -> dict:
    """Choose a k-judge panel using DEV data only.

    criterion="bvd": minimize the decomposed expected cross-entropy
        (bias + variance - diversity; noise is panel-independent), breaking ties
        by higher dev agreement.  This is the diversity-aware rule.
    criterion="agreement": maximize dev agreement with the human label
        (ties broken by lower expected loss).
    """
    M = logq_draws.shape[0]
    rows = []
    for S in combinations(range(M), k):
        d = bvd(logq_draws[list(S)], ystar)
        agr = accuracy(panel_decision(logq_canon, S), gold)
        rows.append({"members": list(S), "agreement": agr, **{
            k_: v for k_, v in d.as_dict().items() if not k_.startswith("member_")}})
    if criterion == "bvd":
        rows.sort(key=lambda r: (r["expected_loss"], -r["agreement"], r["members"]))
    elif criterion == "agreement":
        rows.sort(key=lambda r: (-r["agreement"], r["expected_loss"], r["members"]))
    else:
        raise ValueError(criterion)
    return {"selected": rows[0]["members"], "criterion": criterion, "candidates": rows}


def compare_panels(logq_canon: np.ndarray, gold: np.ndarray, prompt_ids: Sequence,
                   small: Sequence[int], large: Sequence[int],
                   n_boot: int = 10_000, seed: int = 0) -> dict:
    """Agreement of two panels and a prompt-clustered bootstrap CI of the
    difference (small - large), in percentage points."""
    gold = np.asarray(gold)
    ps = panel_decision(logq_canon, small) == gold
    pl = panel_decision(logq_canon, large) == gold
    boot = cluster_bootstrap(lambda idx: 100.0 * (ps[idx].mean() - pl[idx].mean()),
                             prompt_ids, n_boot=n_boot, seed=seed)
    return {
        "small_panel": list(small), "large_panel": list(large),
        "small_agreement_pct": 100.0 * float(ps.mean()),
        "large_agreement_pct": 100.0 * float(pl.mean()),
        "gap_pts": boot["point"], "gap_ci95_pts": [boot["ci_low"], boot["ci_high"]],
        "n_items": int(len(gold)), "n_prompts": boot["n_clusters"], "n_boot": n_boot,
        "judge_calls_small": len(small) * len(gold),
        "judge_calls_large": len(large) * len(gold),
        "judge_call_reduction_pct": 100.0 * (1 - len(small) / len(large)),
    }
