"""Rank selection, reconstruction quality, HRD evaluation and signature matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .consensus import match_columns
from .nmf import kl_divergence

EPS = 1e-12


# ---------------------------------------------------------------- reconstruction

def reconstruction_metrics(V: np.ndarray, W: np.ndarray, H: np.ndarray) -> dict[str, float]:
    """How well W @ H reproduces V: relative Frobenius error, per-sample cosine, KL."""
    R = W @ H
    rel_err = float(np.linalg.norm(V - R) / max(np.linalg.norm(V), EPS))
    num = (V * R).sum(axis=0)
    den = np.linalg.norm(V, axis=0) * np.linalg.norm(R, axis=0)
    cos = num / np.maximum(den, EPS)
    return {
        "rel_error": rel_err,
        "mean_cosine": float(cos.mean()),
        "kl": kl_divergence(V, R),
    }


# ---------------------------------------------------------------- rank selection

@dataclass
class RankPolicy:
    """A rank is *stable* if its mean and minimum signature stability clear the
    thresholds. The selected rank is the largest stable one: more signatures
    always lower the error, so stability is what stops the model from splitting
    noise into extra signatures."""
    min_mean_stability: float = 0.80
    min_signature_stability: float = 0.20


def select_rank(ranks: list[int], mean_stab: list[float], min_stab: list[float],
                policy: RankPolicy) -> tuple[int, str]:
    stable = [k for k, m, lo in zip(ranks, mean_stab, min_stab)
              if m >= policy.min_mean_stability and lo >= policy.min_signature_stability]
    if stable:
        k = max(stable)
        reason = (f"largest rank with mean stability >= {policy.min_mean_stability:.2f} "
                  f"and every signature >= {policy.min_signature_stability:.2f}")
        if k == max(ranks):
            # Real cohorts hold many processes, so stability may never fall off
            # inside the search range. Say so rather than presenting the edge as a choice.
            reason += ("; warning: this is the top of the explored range, so the data may "
                       "support more signatures: widen max_rank or raise the thresholds")
        return k, reason
    best = ranks[int(np.argmax(mean_stab))]
    return best, "no rank met the stability thresholds; chose the most stable rank"


# ---------------------------------------------------------------- HRD evaluation

def _roc_points(y: np.ndarray, score: np.ndarray, max_points: int = 120) -> list[tuple[float, float]]:
    fpr, tpr, _ = roc_curve(y, score)
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).round().astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return [(float(a), float(b)) for a, b in zip(fpr, tpr)]


def evaluate_labels(proportions: np.ndarray, y: np.ndarray, names: list[str],
                    seed: int = 42) -> dict:
    """Score each signature's activity proportion as a predictor of a binary label,
    then a 5-fold cross-validated logistic regression across all signatures.

    proportions: samples x k, rows sum to 1.
    """
    y = np.asarray(y).astype(int)
    per_sig = []
    for i, name in enumerate(names):
        x = proportions[:, i]
        auc = roc_auc_score(y, x)
        p = mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").pvalue
        per_sig.append({
            "signature": name,
            "auroc": float(auc),
            "auprc": float(average_precision_score(y, x)),
            "mann_whitney_p": float(p),
            "median_pos": float(np.median(x[y == 1])),
            "median_neg": float(np.median(x[y == 0])),
        })
    best = max(per_sig, key=lambda r: r["auroc"])
    best_idx = names.index(best["signature"])

    n_splits = int(min(5, y.sum(), (1 - y).sum()))
    lr = None
    if n_splits >= 2:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, random_state=seed))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        prob = cross_val_predict(model, proportions, y, cv=cv, method="predict_proba")[:, 1]
        lr = {
            "auroc": float(roc_auc_score(y, prob)),
            "auprc": float(average_precision_score(y, prob)),
            "n_folds": n_splits,
            "roc": _roc_points(y, prob),
        }
    return {
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "per_signature": per_sig,
        "best_signature": best["signature"],
        "best_roc": _roc_points(y, proportions[:, best_idx]),
        "logistic_regression": lr,
    }


# ---------------------------------------------------------------- matching

def block_normalise(W: np.ndarray, blocks: dict[str, tuple[int, int]]) -> np.ndarray:
    """Rescale each modality block of each signature to sum to 1.

    Multimodal catalogs mix modalities with very different count scales (SBS
    can outweigh SV a hundredfold), so a plain cosine is dominated by SBS.
    Normalising per block gives every modality an equal say in the comparison.
    """
    out = np.array(W, dtype=float, copy=True)
    for a, b in blocks.values():
        out[a:b] /= np.maximum(out[a:b].sum(axis=0, keepdims=True), EPS)
    return out


def match_signatures(found: np.ndarray, reference: np.ndarray, found_names: list[str],
                     ref_names: list[str], blocks: dict[str, tuple[int, int]]) -> list[dict]:
    """One-to-one match found signatures to reference ones (block-normalised cosine)."""
    F, R = block_normalise(found, blocks), block_normalise(reference, blocks)
    if F.shape[1] >= R.shape[1]:
        perm, sims = match_columns(F, R)
        pairs = [(int(perm[j]), j, float(sims[j])) for j in range(R.shape[1])]
    else:
        perm, sims = match_columns(R, F)
        pairs = [(i, int(perm[i]), float(sims[i])) for i in range(F.shape[1])]
    rows = []
    for fi, rj, s in sorted(pairs, key=lambda t: t[0]):
        per_mod = {}
        for mod, (a, b) in blocks.items():
            x, z = F[a:b, fi], R[a:b, rj]
            per_mod[mod] = float(x @ z / max(np.linalg.norm(x) * np.linalg.norm(z), EPS))
        rows.append({"found": found_names[fi], "reference": ref_names[rj],
                     "cosine": s, "per_modality": per_mod})
    return rows
