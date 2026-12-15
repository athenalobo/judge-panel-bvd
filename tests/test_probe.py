import numpy as np
import pytest

pytest.importorskip("flax")

from jpbvd.metrics import auroc
from jpbvd.probes.train import apply_gate, gating_threshold, grouped_val_split, train_probe


def test_grouped_split_keeps_groups_together():
    g = np.repeat(np.arange(50), 3)
    tr, va = grouped_val_split(g, 0.1, seed=0)
    assert set(g[tr]).isdisjoint(set(g[va])) and len(set(g[va])) == 5


def test_probe_learns_and_is_seed_dependent():
    rng = np.random.default_rng(0)
    n, d = 2000, 64
    w = rng.normal(size=d)
    X = rng.normal(size=(n, d)) * rng.uniform(0.5, 5, size=d) + 3.0
    y = ((X - 3.0) @ w / np.sqrt(d) + 0.1 * rng.normal(size=n) > 0.5).astype(int)
    groups = np.repeat(np.arange(n // 8), 8)
    p0 = train_probe(X[:1500], y[:1500], groups[:1500], seed=0, lr=1e-2, max_epochs=200, patience=20)
    p1 = train_probe(X[:1500], y[:1500], groups[:1500], seed=1, lr=1e-2, max_epochs=200, patience=20)
    assert auroc(p0.score(X[1500:]), y[1500:]) > 0.98
    assert not np.allclose(p0.w, p1.w)


def test_gating():
    dev = np.arange(100, dtype=float)
    thr = gating_threshold(dev, 0.9)
    assert np.mean(dev <= thr) == pytest.approx(0.9, abs=0.011)
    scores = np.array([0.1, 0.2, 0.9, 0.95])
    out = apply_gate(scores, np.array([0, 0, 1, 1]), threshold=0.5)
    assert out == {"retention": 0.5, "unsupported_rate_before": 0.5, "unsupported_rate_after": 0.0,
                   "n": 4, "n_kept": 2}
