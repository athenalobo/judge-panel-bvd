"""Prompt-disjoint dev/test split."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def prompt_disjoint_split(prompt_ids: Sequence, dev_frac: float = 0.5, seed: int = 0) -> dict:
    """Assign whole prompts to dev or test.  Returns {prompt_id: 'dev'|'test'}."""
    uniq = sorted(set(prompt_ids), key=str)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_dev = int(round(dev_frac * len(uniq)))
    dev = {uniq[i] for i in perm[:n_dev]}
    return {p: ("dev" if p in dev else "test") for p in uniq}
