import itertools

import numpy as np
import pytest

from jpbvd.bootstrap import cluster_bootstrap
from jpbvd.metrics import accuracy, auroc, cohen_kappa
from jpbvd.splits import prompt_disjoint_split


def test_kappa_known_values():
    # 2x2 table [[20, 5], [10, 15]]: po = .7, pe = .5*.6 + .5*.4 = .5 -> kappa = .4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([0, 1, 1, 0], [0, 1, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) == 1.0


def test_auroc_matches_pairwise_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 5, 60).astype(float)
        y = rng.integers(0, 2, 60)
        if y.min() == y.max():
            continue
        pos, neg = s[y == 1], s[y == 0]
        brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg)])
        assert auroc(s, y) == pytest.approx(brute)
    assert auroc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0
    with pytest.raises(ValueError):
        auroc([1, 2], [1, 1])


def test_accuracy():
    assert accuracy([1, 0, 1, 1], [1, 1, 1, 0]) == 0.5


def test_cluster_bootstrap_resamples_whole_clusters():
    clusters = np.repeat(np.arange(30), 4)
    seen_sizes = []

    def stat(idx):
        # every drawn cluster contributes all of its 4 members
        _, counts = np.unique(clusters[idx], return_counts=True)
        seen_sizes.extend((counts % 4).tolist())
        return float(len(idx))

    out = cluster_bootstrap(stat, clusters, n_boot=200, seed=1)
    assert set(seen_sizes) == {0}
    assert out["ci_low"] == out["ci_high"] == 120.0 and out["n_clusters"] == 30


def test_cluster_bootstrap_ci_brackets_point_and_is_deterministic():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(150), 4)
    x = rng.normal(size=600)
    a = cluster_bootstrap(lambda i: x[i].mean(), clusters, n_boot=500, seed=3)
    b = cluster_bootstrap(lambda i: x[i].mean(), clusters, n_boot=500, seed=3)
    assert a["ci_low"] < a["point"] < a["ci_high"]
    assert np.array_equal(a["draws"], b["draws"])


def test_prompt_disjoint_split():
    prompts = [f"p{i}" for i in range(300)]
    resp = [p for p in prompts for _ in range(4)]
    sp = prompt_disjoint_split(resp, 0.5, seed=0)
    dev = [p for p in resp if sp[p] == "dev"]
    assert len(dev) == 600 and len(resp) - len(dev) == 600
    assert sp == prompt_disjoint_split(list(reversed(resp)), 0.5, seed=0)
