"""A synthetic multimodal tumour cohort with known ground-truth signatures.

Real PCAWG matrices and HRD calls are controlled-access, so the pipeline ships
with a simulator that produces a catalog with the same shape and quirks:

* 295 channels in the SBS96 + ID83 + CNV84 + SV32 layout,
* six planted multimodal signatures whose shapes are *loosely inspired* by
  well-known processes (clock-like, HRD, tobacco, APOBEC, mismatch-repair
  deficiency, chromothripsis). They are hand-built from simple rules, not
  copies of COSMIC reference signatures,
* cancer-type-specific exposure patterns and an HRD+ label with realistic noise
  (some labelled tumours show weak HRD activity, some unlabelled ones show some),
* optionally (``sbs_pseudocounts=10_000``) the SBS block rescaled to 10,000
  pseudo-counts per tumour, as in the PCAWG multimodal matrix, while ID / CNV /
  SV stay as raw counts. This is off by default: per-tumour rescaling of one
  block breaks the exact low-rank structure, and on this cohort it makes a
  7th stable component appear (see README, "What the synthetic run shows").

Because the truth is known, a run on this cohort can report how well each
planted signature was recovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channels import MODALITIES, all_channels

SIGNATURES = ["Clock", "HRD", "Tobacco", "APOBEC", "MMRd", "Chromothripsis"]


def _sbs_parts(name: str) -> tuple[str, str, str, str]:
    left, rest = name.split("[")
    mut, right = rest.split("]")
    ref, alt = mut.split(">")
    return left, ref, alt, right


def _shape(name: str, sig: str, mod: str) -> float:
    """Rule-based channel weight for a planted signature (before noise)."""
    if mod == "SBS96":
        left, ref, alt, right = _sbs_parts(name)
        if sig == "Clock":
            return 12.0 if (ref, alt, right) == ("C", "T", "G") else 0.7
        if sig == "HRD":
            return 1.3 if (ref, alt) == ("C", "G") else 1.0
        if sig == "Tobacco":
            return 8.0 if (ref, alt) == ("C", "A") else (0.8 if ref == "C" else 0.4)
        if sig == "APOBEC":
            return 15.0 if left == "T" and ref == "C" and alt in "TG" and right in "AT" else 0.2
        if sig == "MMRd":
            if (ref, alt, right) == ("C", "T", "G"):
                return 6.0
            return 3.0 if (ref, alt) == ("T", "C") else 0.5
        if sig == "Chromothripsis":
            return 1.6 if (ref, alt) == ("T", "C") else 1.0
    if mod == "ID83":
        size, kind, cls, n = name.split(":")
        if sig == "Clock":
            return 4.0 if (size, cls) == ("1", "T") and int(n) >= 3 else 0.4
        if sig == "HRD":
            if cls == "M":
                return {"5": 12.0, "4": 5.0, "3": 3.0, "2": 1.5}[size]
            return 4.0 if (size, kind, cls, n) == ("5", "Del", "R", "0") else 0.3
        if sig == "Tobacco":
            return 6.0 if (size, kind, cls) == ("1", "Del", "C") else 0.4
        if sig == "MMRd":
            if (size, cls, n) in {("1", "T", "5"), ("1", "T", "4")}:
                return 25.0 if kind == "Del" else 10.0
            return 6.0 if (size, kind, cls, n) == ("1", "Del", "C", "5") else 0.2
        return 1.0
    if mod == "CNV84":
        cn, state, size = name.split(":")
        big = size in {"1Mb-6Mb", "6Mb-17Mb"}
        if sig == "Clock":
            return 10.0 if (cn, state, size) == ("2", "het", ">17Mb") else 0.3
        if sig == "HRD":
            if state == "LOH" and cn in {"1", "2"} and big:
                return 8.0
            return 5.0 if (cn, state) == ("3-4", "het") and big else 0.3
        if sig == "Tobacco":
            return 3.0 if (cn, state) == ("3-4", "het") and size in {"100kb-1Mb", "1Mb-6Mb"} else 0.5
        if sig == "Chromothripsis":
            if state == "het" and cn in {"5-8", "9+"} and size in {"100kb-1Mb", "1Mb-6Mb"}:
                return 6.0
            if (cn, state) == ("3-4", "LOH") and big:
                return 4.0
            return 3.0 if state == "homdel" else 0.3
        return 1.0
    if mod == "SV32":
        clustered = name.startswith("clustered")
        if sig == "HRD":
            return {"non-clustered_tds_1-10Kb": 10.0, "non-clustered_tds_10-100Kb": 8.0,
                    "non-clustered_del_1-10Kb": 8.0, "non-clustered_del_10-100Kb": 4.0}.get(name, 0.5)
        if sig == "APOBEC":
            return 3.0 if clustered and not name.endswith("trans") else 0.5
        if sig == "Chromothripsis":
            if name == "clustered_trans":
                return 6.0
            return 6.0 if clustered and any(s in name for s in ("10-100Kb", "100Kb-1Mb", "1Mb-10Mb")) else 0.4
        return 1.0
    raise ValueError(mod)


# Expected mutations per unit of exposure, per modality (SBS is the unit).
RATES = {
    "Clock":          {"SBS96": 1.0, "ID83": 0.05, "CNV84": 0.004, "SV32": 0.002},
    "HRD":            {"SBS96": 1.0, "ID83": 0.12, "CNV84": 0.030, "SV32": 0.030},
    "Tobacco":        {"SBS96": 1.0, "ID83": 0.03, "CNV84": 0.010, "SV32": 0.004},
    "APOBEC":         {"SBS96": 1.0, "ID83": 0.01, "CNV84": 0.004, "SV32": 0.008},
    "MMRd":           {"SBS96": 1.0, "ID83": 0.30, "CNV84": 0.001, "SV32": 0.001},
    "Chromothripsis": {"SBS96": 0.5, "ID83": 0.02, "CNV84": 0.050, "SV32": 0.060},
}

# Cancer type -> (share of cohort, {signature: (probability active, median exposure)}).
COHORT_MIX = {
    "Ovary":    (0.12, {"HRD": (0.50, 8000), "Chromothripsis": (0.40, 3000)}),
    "Breast":   (0.20, {"APOBEC": (0.40, 3000), "HRD": (0.20, 6000), "Chromothripsis": (0.15, 2500)}),
    "Lung":     (0.15, {"Tobacco": (0.85, 20000), "APOBEC": (0.25, 2500)}),
    "ColoRect": (0.12, {"MMRd": (0.15, 30000)}),
    "Liver":    (0.13, {"Chromothripsis": (0.30, 2500), "Tobacco": (0.10, 3000)}),
    "Panc":     (0.14, {"HRD": (0.08, 6000), "Chromothripsis": (0.20, 2500)}),
    "Prost":    (0.14, {"HRD": (0.08, 5000), "Chromothripsis": (0.25, 2000)}),
}


@dataclass
class SyntheticCohort:
    V: np.ndarray                      # channels x samples (pseudo-)counts
    channels: list[str]
    samples: list[str]
    groups: list[str]                  # cancer type per sample
    labels: np.ndarray                 # 1 = HRD+ (the label a clinician would have)
    truth: np.ndarray                  # channels x 6 planted signatures, columns sum to 1
    truth_names: list[str] = field(default_factory=lambda: list(SIGNATURES))
    exposures: np.ndarray | None = None  # 6 x samples


def simulate_cohort(n_samples: int = 800, seed: int = 7,
                    sbs_pseudocounts: int | None = None) -> SyntheticCohort:
    rng = np.random.default_rng(seed)
    channels = all_channels()
    sig_index = {s: i for i, s in enumerate(SIGNATURES)}

    # Per-modality, rate-weighted profiles (not normalised across modalities).
    shapes = []
    for sig in SIGNATURES:
        parts = []
        for mod, names in MODALITIES.items():
            w = np.array([_shape(n, sig, mod) for n in names])
            parts.append(RATES[sig][mod] * rng.dirichlet(300.0 * w / w.sum() + 1e-3))
        shapes.append(np.concatenate(parts))
    P = np.stack(shapes, axis=1)                         # channels x 6 (mutations per unit exposure)
    truth = P / P.sum(axis=0, keepdims=True)

    types = list(COHORT_MIX)
    shares = np.array([COHORT_MIX[t][0] for t in types])
    groups = list(rng.choice(types, size=n_samples, p=shares / shares.sum()))
    groups.sort(key=types.index)

    E = np.zeros((len(SIGNATURES), n_samples))
    labels = np.zeros(n_samples, dtype=int)
    for j, g in enumerate(groups):
        E[sig_index["Clock"], j] = rng.lognormal(np.log(2500), 0.5)
        for sig, (p_active, median) in COHORT_MIX[g][1].items():
            if rng.random() < p_active:
                E[sig_index[sig], j] = rng.lognormal(np.log(median), 0.6)
                if sig == "HRD":
                    labels[j] = 1
                    if rng.random() < 0.06:          # labelled HRD+ but weak scar
                        E[sig_index[sig], j] *= 0.15
        if labels[j] == 0 and g in {"Ovary", "Breast", "Panc", "Prost"} and rng.random() < 0.03:
            E[sig_index["HRD"], j] = rng.lognormal(np.log(1500), 0.5)  # unlabelled HRD-like

    V = rng.poisson(P @ E).astype(np.float64)
    if sbs_pseudocounts:
        a, b = 0, len(MODALITIES["SBS96"])
        tot = np.maximum(V[a:b].sum(axis=0, keepdims=True), 1.0)
        V[a:b] = np.round(V[a:b] / tot * sbs_pseudocounts)

    samples = [f"{g}::SIM{j:04d}" for j, g in enumerate(groups)]
    return SyntheticCohort(V=V, channels=channels, samples=samples, groups=groups,
                           labels=labels, truth=truth, exposures=E)
