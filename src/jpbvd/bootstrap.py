"""Prompt-clustered (cluster) bootstrap.

Responses that share a prompt are not independent, so we resample *prompts*
with replacement and carry along every response of each drawn prompt.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def cluster_bootstrap(stat: Callable[[np.ndarray], float], clusters: Sequence,
                      n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """``stat(idx)`` receives an integer index array into the items (with
    repeats) and returns a scalar.  Returns point estimate, percentile CI and
    the bootstrap draws."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == c) for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(len(clusters))))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[c] for c in pick])
        draws[b] = stat(idx)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi),
            "alpha": alpha, "n_boot": n_boot, "n_clusters": int(len(uniq)),
            "draws": draws}
