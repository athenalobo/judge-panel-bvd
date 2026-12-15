"""Linear probes in JAX / Flax NNX, and threshold gating.

Target: 1 = unsupported sentence.  The probe is logistic regression on
standardized residual activations (standardization statistics from the probe's
own training fold).  A seed controls the prompt-grouped train/validation split
used for early stopping, the initialization, and minibatch order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import auroc


def grouped_val_split(groups, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_frac * len(uniq))))
    val_g = set(rng.permutation(uniq)[:n_val].tolist())
    is_val = np.array([g in val_g for g in groups])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


@dataclass
class ProbeModel:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float
    epochs_run: int
    best_val_auroc: float

    def score(self, X: np.ndarray) -> np.ndarray:
        """Logit of P(unsupported)."""
        return ((X - self.mean) / self.std) @ self.w + self.b


def train_probe(X: np.ndarray, y: np.ndarray, groups, seed: int, *, val_frac=0.1, lr=1e-3,
                weight_decay=1e-2, batch_size=256, max_epochs=200, patience=10) -> ProbeModel:
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    class LinearProbe(nnx.Module):
        def __init__(self, d: int, *, rngs: nnx.Rngs):
            self.linear = nnx.Linear(d, 1, rngs=rngs)

        def __call__(self, x):
            return self.linear(x)[..., 0]

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    tr, va = grouped_val_split(groups, val_frac, seed)
    mean = X[tr].mean(0)
    std = X[tr].std(0) + 1e-6
    Xs = (X - mean) / std

    model = LinearProbe(X.shape[1], rngs=nnx.Rngs(seed))
    opt = nnx.Optimizer(model, optax.adamw(lr, weight_decay=weight_decay), wrt=nnx.Param)

    @nnx.jit
    def step(model, opt, xb, yb):
        def loss_fn(m):
            return optax.sigmoid_binary_cross_entropy(m(xb), yb).mean()
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        opt.update(model, grads)
        return loss

    @nnx.jit
    def predict(model, x):
        return model(x)

    rng = np.random.default_rng(seed)
    best = (-np.inf, None, None)
    bad = 0
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), batch_size):
            bi = perm[i:i + batch_size]
            step(model, opt, jnp.asarray(Xs[bi]), jnp.asarray(y[bi]))
        val_auc = auroc(np.asarray(predict(model, jnp.asarray(Xs[va]))), y[va])
        if val_auc > best[0] + 1e-5:
            k = np.asarray(model.linear.kernel[...])[:, 0].copy()
            bias = float(np.asarray(model.linear.bias[...])[0])
            best, bad = (val_auc, k, bias), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return ProbeModel(mean=mean, std=std, w=best[1], b=best[2], epochs_run=epoch,
                      best_val_auroc=float(best[0]))


def gating_threshold(dev_scores: np.ndarray, retention: float) -> float:
    """Keep sentences with score <= threshold; threshold is the ``retention``
    quantile of dev scores, so ~``retention`` of dev sentences are kept."""
    return float(np.quantile(dev_scores, retention))


def apply_gate(scores: np.ndarray, unsupported: np.ndarray, threshold: float) -> dict:
    unsupported = np.asarray(unsupported).astype(float)
    keep = np.asarray(scores) <= threshold
    return {"retention": float(keep.mean()),
            "unsupported_rate_before": float(unsupported.mean()),
            "unsupported_rate_after": float(unsupported[keep].mean()) if keep.any() else float("nan"),
            "n": int(len(keep)), "n_kept": int(keep.sum())}
