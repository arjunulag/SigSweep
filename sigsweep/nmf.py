"""Poisson (KL-divergence) NMF, bootstrap resampling and NNLS refitting.

This is the numerical core of de novo signature extraction, written in plain
NumPy so that each replicate is a small, deterministic, cacheable unit of work:

    V  (channels x samples)  ~=  W (channels x k)  @  H (k x samples)

W holds the signatures (each column sums to 1), H the per-sample activities.
Multiplicative updates minimise the generalised KL divergence, which is the
maximum-likelihood objective when mutation counts are Poisson.

Performance note: with k of 2-10 the matrix products have a tiny inner
dimension, and a multi-threaded BLAS is several times *slower* than a single
thread on them. Run with ``OPENBLAS_NUM_THREADS=1`` (the Flyte environments
and ``run.py`` set it) and get parallelism from running replicates side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

EPS = 1e-12


@dataclass
class NMFFit:
    W: np.ndarray          # channels x k, columns sum to 1
    H: np.ndarray          # k x samples
    kl: float              # final KL divergence on the matrix it was fitted to
    n_iter: int
    converged: bool


def kl_divergence(V: np.ndarray, WH: np.ndarray) -> float:
    """Generalised KL divergence D(V || WH), treating 0 * log(0) as 0."""
    WH = np.maximum(WH, EPS)
    pos = V > 0
    return float(np.sum(V[pos] * np.log(V[pos] / WH[pos])) - V.sum() + WH.sum())


def poisson_bootstrap(V: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample every count from a Poisson centred on the observed value.

    Fitting NMF to many resampled catalogs, rather than to the same one with
    different seeds, tests whether a signature survives sampling noise, which
    is what the stability score downstream measures.
    """
    return rng.poisson(V).astype(np.float64)


def kl_nmf(
    V: np.ndarray,
    k: int,
    seed: int,
    max_iter: int = 5000,
    tol: float = 1e-5,
    check_every: int = 20,
) -> NMFFit:
    """Fit V ~= W @ H with Lee & Seung multiplicative updates for KL divergence.

    Stops when the relative improvement in KL over ``check_every`` iterations
    falls below ``tol``.
    """
    V64 = np.asarray(V, dtype=np.float64)
    if V64.ndim != 2 or (V64 < 0).any():
        raise ValueError("V must be a non-negative 2-D matrix")
    rng = np.random.default_rng(seed)
    n_channels, n_samples = V64.shape
    scale = np.sqrt(max(V64.mean(), EPS) / k)
    # Iterate in float32 (about 2x faster, ample precision for multiplicative
    # updates) and measure the objective in float64.
    V = V64.astype(np.float32)
    W = (rng.uniform(0.5, 1.5, size=(n_channels, k)) * scale).astype(np.float32)
    H = (rng.uniform(0.5, 1.5, size=(k, n_samples)) * scale).astype(np.float32)
    tiny = np.float32(1e-10)

    prev = kl_divergence(V64, (W @ H).astype(np.float64))
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        WH = np.maximum(W @ H, tiny)
        H *= (W.T @ (V / WH)) / (W.sum(axis=0)[:, None] + tiny)
        WH = np.maximum(W @ H, tiny)
        W *= ((V / WH) @ H.T) / (H.sum(axis=1)[None, :] + tiny)
        if it % check_every == 0:
            cur = kl_divergence(V64, (W @ H).astype(np.float64))
            if prev - cur <= tol * max(prev, EPS):
                prev = cur
                converged = True
                break
            prev = cur

    W, H = W.astype(np.float64), H.astype(np.float64)
    totals = W.sum(axis=0)
    totals[totals <= 0] = 1.0
    W = W / totals
    H = H * totals[:, None]
    return NMFFit(W=W, H=H, kl=float(prev), n_iter=it, converged=converged)


def nnls_refit(V: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Activities H >= 0 minimising ||V[:, j] - W H[:, j]|| for each sample j."""
    V = np.asarray(V, dtype=np.float64)
    H = np.empty((W.shape[1], V.shape[1]))
    for j in range(V.shape[1]):
        H[:, j], _ = nnls(W, V[:, j])
    return H
