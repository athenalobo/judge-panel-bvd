import numpy as np
import pytest

from jpbvd.decomposition import (bvd, combine, centroid, family_diversity_summary, kl,
                                 log_normalize, marginal_diversity_gain, pairwise_diversity)


def rand_logq(rng, M, R, N, K, scale=2.0):
    return log_normalize(rng.normal(scale=scale, size=(M, R, N, K)))


def rand_ystar(rng, N, K, n_ann=2):
    """Soft labels from n_ann one-hot annotations per item."""
    y = np.zeros((N, K))
    for _ in range(n_ann):
        y[np.arange(N), rng.integers(0, K, N)] += 1.0 / n_ann
    return y


@pytest.mark.parametrize("M,R,N,K", [(5, 8, 40, 2), (3, 4, 25, 3), (1, 6, 10, 2), (2, 1, 7, 4)])
def test_identity_exact(M, R, N, K):
    rng = np.random.default_rng(M * 100 + R)
    logq, ystar = rand_logq(rng, M, R, N, K), rand_ystar(rng, N, K)
    d = bvd(logq, ystar)
    assert d.reconstructed == pytest.approx(d.expected_loss, abs=1e-10)
    assert d.diversity >= -1e-12 and d.variance >= -1e-12 and d.bias >= -1e-12
    assert np.isclose(d.member_diversity.sum(), d.diversity)


def test_identity_weighted():
    rng = np.random.default_rng(1)
    logq, ystar = rand_logq(rng, 4, 5, 30, 2), rand_ystar(rng, 30, 2, n_ann=3)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    d = bvd(logq, ystar, weights=w)
    assert d.reconstructed == pytest.approx(d.expected_loss, abs=1e-10)


def test_expected_loss_is_brute_force_cross_entropy():
    """E over draws and over each annotator's one-hot label of -log q_bar[y]."""
    rng = np.random.default_rng(2)
    M, R, N, K = 3, 4, 12, 2
    logq = rand_logq(rng, M, R, N, K)
    ann = rng.integers(0, K, size=(2, N))
    ystar = np.zeros((N, K))
    for a in ann:
        ystar[np.arange(N), a] += 0.5
    brute = 0.0
    for r in range(R):
        for n in range(N):
            # geometric mean, renormalized
            g = np.exp(np.mean(logq[:, r, n], axis=0))
            g /= g.sum()
            brute += np.mean([-np.log(g[a[n]]) for a in ann])
    brute /= R * N
    assert bvd(logq, ystar).expected_loss == pytest.approx(brute, rel=1e-12)


def test_terms_brute_force():
    rng = np.random.default_rng(3)
    M, R, N, K = 2, 3, 5, 2
    logq = rand_logq(rng, M, R, N, K)
    ystar = rand_ystar(rng, N, K)
    q = np.exp(logq)
    cent = np.exp(np.mean(logq, axis=1)); cent /= cent.sum(-1, keepdims=True)
    qbar = np.exp(np.mean(logq, axis=0)); qbar /= qbar.sum(-1, keepdims=True)

    def KL(p, r):
        m = p > 0
        return float(np.sum(p[m] * np.log(p[m] / r[m])))

    bias = np.mean([[KL(ystar[n], cent[i, n]) for n in range(N)] for i in range(M)])
    var = np.mean([[[KL(cent[i, n], q[i, r, n]) for n in range(N)] for r in range(R)] for i in range(M)])
    div = np.mean([[[KL(qbar[r, n], q[i, r, n]) for n in range(N)] for r in range(R)] for i in range(M)])
    noise = np.mean([-sum(p * np.log(p) for p in ystar[n] if p > 0) for n in range(N)])
    d = bvd(logq, ystar)
    assert (d.bias, d.variance, d.diversity, d.noise) == pytest.approx((bias, var, div, noise), rel=1e-10)


def test_single_member_has_zero_diversity_and_identical_members_too():
    rng = np.random.default_rng(4)
    lq = rand_logq(rng, 1, 5, 10, 2)
    ys = rand_ystar(rng, 10, 2)
    assert bvd(lq, ys).diversity == pytest.approx(0.0, abs=1e-12)
    assert bvd(np.concatenate([lq, lq]), ys).diversity == pytest.approx(0.0, abs=1e-12)


def test_combiner_is_normalized_geometric_mean():
    p = np.array([[0.9, 0.1], [0.5, 0.5]])
    g = np.sqrt(p[0] * p[1]); g /= g.sum()
    assert np.allclose(np.exp(combine(np.log(p))), g)
    assert np.allclose(np.exp(centroid(np.log(p)[None], axis=1))[0], g)


def test_kl_handles_zero_label_mass():
    assert kl(None, np.log(np.array([0.25, 0.75])), p=np.array([0.0, 1.0])) == pytest.approx(-np.log(0.75))


def test_family_summary_and_marginal_gain():
    rng = np.random.default_rng(5)
    base = rand_logq(rng, 1, 6, 50, 2)
    near = log_normalize(base + 0.05 * rng.normal(size=base.shape))   # same-family clone
    far = rand_logq(rng, 1, 6, 50, 2)
    logq = np.concatenate([base, near, far])
    ys = rand_ystar(rng, 50, 2)
    pair = pairwise_diversity(logq, ys)
    assert np.allclose(pair, pair.T) and np.allclose(np.diag(pair), 0)
    s = family_diversity_summary(pair, ["a", "a", "b"])
    assert s["n_same_pairs"] == 1 and s["n_cross_pairs"] == 2
    assert s["ratio_same_over_cross"] < 0.1
    assert marginal_diversity_gain(logq, ys, [0], 1) < marginal_diversity_gain(logq, ys, [0], 2)


def test_input_validation():
    with pytest.raises(ValueError):
        bvd(np.zeros((2, 2, 3)), np.ones((3, 2)) / 2)
    with pytest.raises(ValueError):
        bvd(np.zeros((2, 2, 3, 2)), np.ones((3, 2)))
