"""Catalog bundles: the one file every pipeline task reads.

A bundle is a compressed ``.npz`` holding the count matrix plus everything
needed to interpret it. Tasks pass it around as a single ``flyte.io.File``,
which keeps task inputs small and lets Flyte cache on content.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

UNLABELLED = -1


@dataclass
class Catalog:
    V: np.ndarray                          # channels x samples
    channels: list[str]
    samples: list[str]
    labels: np.ndarray                     # per sample: 1, 0, or UNLABELLED
    groups: list[str]                      # per sample, e.g. cancer type ("" if unknown)
    truth: np.ndarray | None = None        # channels x t, planted signatures (synthetic only)
    truth_names: list[str] = field(default_factory=list)
    reference: np.ndarray | None = None    # channels x r, signatures to compare against
    reference_names: list[str] = field(default_factory=list)

    @property
    def labelled(self) -> np.ndarray:
        return self.labels != UNLABELLED

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.V, dtype=np.float64).tobytes())
        h.update("\x00".join(self.channels + self.samples).encode())
        h.update(np.ascontiguousarray(self.labels, dtype=np.int64).tobytes())
        return h.hexdigest()[:16]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        arrays = dict(V=self.V, channels=np.array(self.channels), samples=np.array(self.samples),
                      labels=self.labels.astype(np.int64), groups=np.array(self.groups))
        if self.truth is not None:
            arrays.update(truth=self.truth, truth_names=np.array(self.truth_names))
        if self.reference is not None:
            arrays.update(reference=self.reference, reference_names=np.array(self.reference_names))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        z = np.load(path, allow_pickle=False)
        get = lambda k: z[k] if k in z.files else None  # noqa: E731
        return cls(
            V=z["V"].astype(np.float64),
            channels=[str(x) for x in z["channels"]],
            samples=[str(x) for x in z["samples"]],
            labels=z["labels"].astype(int),
            groups=[str(x) for x in z["groups"]],
            truth=get("truth"),
            truth_names=[str(x) for x in z["truth_names"]] if "truth_names" in z.files else [],
            reference=get("reference"),
            reference_names=[str(x) for x in z["reference_names"]] if "reference_names" in z.files else [],
        )


# ------------------------------------------------------------------ TSV loaders

def _parse_bool(x) -> int:
    s = str(x).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "hrd+", "pos", "positive"}:
        return 1
    if s in {"0", "false", "f", "no", "n", "hrd-", "neg", "negative"}:
        return 0
    raise ValueError(f"cannot read label value {x!r}")


def read_matrix(path: str | Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Read a channels x samples TSV (first column = channel names)."""
    df = pd.read_csv(path, sep="\t", index_col=0)
    if df.shape[0] > df.shape[1] * 5:
        raise ValueError(f"{path}: expected channels as rows and samples as columns")
    V = df.to_numpy(dtype=np.float64)
    if np.isnan(V).any() or (V < 0).any():
        raise ValueError(f"{path}: matrix must be non-negative with no missing values")
    return V, [str(c) for c in df.index], [str(s) for s in df.columns]


def read_labels(path: str | Path, samples: list[str]) -> tuple[np.ndarray, list[str]]:
    """Read a ``sample<TAB>label[<TAB>group]`` file and align it to ``samples``.

    Samples absent from the file are UNLABELLED: they still take part in
    signature discovery, just not in the label evaluation.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    if not {"sample", "label"} <= set(df.columns):
        raise ValueError(f"{path}: needs columns 'sample' and 'label'")
    df = df.drop_duplicates("sample").set_index("sample")
    labels = np.full(len(samples), UNLABELLED, dtype=int)
    groups = [""] * len(samples)
    for i, s in enumerate(samples):
        if s in df.index:
            labels[i] = _parse_bool(df.at[s, "label"])
            if "group" in df.columns and isinstance(df.at[s, "group"], str):
                groups[i] = df.at[s, "group"]
    return labels, groups


def read_signatures(path: str | Path, channels: list[str]) -> tuple[np.ndarray, list[str]]:
    """Read a channels x signatures TSV and reorder rows to ``channels``."""
    df = pd.read_csv(path, sep="\t", index_col=0)
    df.index = [str(c) for c in df.index]
    missing = [c for c in channels if c not in df.index]
    if missing:
        raise ValueError(f"{path}: {len(missing)} catalog channels missing, e.g. {missing[:3]}")
    W = df.loc[channels].to_numpy(dtype=np.float64)
    return W / np.maximum(W.sum(axis=0, keepdims=True), 1e-12), [str(c) for c in df.columns]


def group_from_sample(sample: str) -> str:
    """PCAWG-style keys are ``Histology::specimen``; use the histology as the group."""
    return sample.split("::", 1)[0] if "::" in sample else ""
