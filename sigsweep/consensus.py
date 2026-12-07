"""Turn many NMF replicates at one rank into consensus signatures + stability.

Each replicate contributes exactly k signatures, but in arbitrary order. We
align them with a constrained clustering: every replicate's k signatures are
assigned one-to-one to k centroids (Hungarian matching on cosine distance),
centroids are re-estimated, and the loop repeats until the assignment stops
changing. The silhouette of the resulting clusters (cosine metric) is the
stability of each consensus signature: near 1 means every bootstrap found the
same signature, near 0 means the rank is splitting noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_samples

EPS = 1e-12


def _unit(X: np.ndarray, axis: int = 0) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=axis, keepdims=True), EPS)


def cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity between the columns of A (n x a) and B (n x b) -> a x b."""
    return _unit(A).T @ _unit(B)


def match_columns(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best one-to-one pairing of the columns of A to the columns of B.

    Returns ``(perm, sims)`` where column ``perm[i]`` of A pairs with column i
    of B, with cosine similarity ``sims[i]``. A may have more columns than B.
    """
    sim = cosine_matrix(A, B)
    rows, cols = linear_sum_assignment(-sim)
    perm = np.empty(B.shape[1], dtype=int)
    perm[cols] = rows
    return perm, sim[perm, np.arange(B.shape[1])]


@dataclass
class Consensus:
    signatures: np.ndarray       # channels x k, columns sum to 1
    stability: np.ndarray        # k: mean silhouette of each signature's cluster
    cluster_cosine: np.ndarray   # k: mean cosine of cluster members to centroid
    n_replicates: int
    n_iter: int

    @property
    def mean_stability(self) -> float:
        return float(self.stability.mean())

    @property
    def min_stability(self) -> float:
        return float(self.stability.min())


def consensus(replicates: list[np.ndarray], errors: list[float] | None = None,
              max_iter: int = 100) -> Consensus:
    """Cluster ``R`` replicate signature matrices (each channels x k) into k centroids."""
    if not replicates:
        raise ValueError("need at least one replicate")
    k = replicates[0].shape[1]
    if any(r.shape != replicates[0].shape for r in replicates):
        raise ValueError("all replicates must have the same shape")

    # Start from the best-fitting replicate so the centroids begin at a real solution.
    start = int(np.argmin(errors)) if errors is not None else 0
    centroids = replicates[start].copy()
    perms = None
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        new_perms = [match_columns(r, centroids)[0] for r in replicates]
        aligned = np.stack([r[:, p] for r, p in zip(replicates, new_perms)])  # R x C x k
        centroids = aligned.mean(axis=0)
        centroids /= np.maximum(centroids.sum(axis=0, keepdims=True), EPS)
        if perms is not None and all(np.array_equal(a, b) for a, b in zip(perms, new_perms)):
            break
        perms = new_perms

    aligned = np.stack([r[:, p] for r, p in zip(replicates, perms)])
    members = aligned.transpose(0, 2, 1).reshape(-1, aligned.shape[1])  # (R*k) x C
    labels = np.tile(np.arange(k), len(replicates))
    member_cos = np.einsum("rck,ck->rk", _unit(aligned, axis=1), _unit(centroids))
    cluster_cosine = member_cos.mean(axis=0)

    if k == 1 or len(replicates) < 2:
        # Silhouette is undefined with one cluster; fall back to cohesion.
        stability = cluster_cosine.copy()
    else:
        sil = silhouette_samples(members + EPS, labels, metric="cosine")
        stability = np.array([sil[labels == i].mean() for i in range(k)])

    return Consensus(signatures=centroids, stability=stability,
                     cluster_cosine=cluster_cosine,
                     n_replicates=len(replicates), n_iter=n_iter)
