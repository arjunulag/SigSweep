"""Build a labels file for the PCAWG multimodal matrix.

The matrix keys tumours as ``Histology::icgc_specimen_id``; HRD calls are keyed
by aliquot UUID. The PCAWG sample sheet bridges the two. This writes the
``sample / label / group`` TSV that ``run.py --labels`` reads.

    python -m sigsweep.pcawg pcawg_metadata.tsv PCAWG_HRD_STATUS.txt labels.tsv

Nothing here ships data: it runs against files you already have access to.
"""

from __future__ import annotations

import sys

import pandas as pd


def build_hrd_labels(metadata_tsv: str, hrd_status_tsv: str) -> pd.DataFrame:
    meta = pd.read_csv(metadata_tsv, sep="\t", dtype=str)
    meta["sample"] = meta["histology_abbreviation"] + "::" + meta["icgc_specimen_id"]
    hrd = pd.read_csv(hrd_status_tsv, sep="\t", dtype=str)
    hrd = hrd.rename(columns={"sample": "tumour_specimen_aliquot_id"})
    merged = meta[["sample", "tumour_specimen_aliquot_id", "histology_abbreviation"]].merge(
        hrd[["tumour_specimen_aliquot_id", "is_hrd"]], on="tumour_specimen_aliquot_id", how="inner")
    merged["label"] = merged["is_hrd"].str.strip().str.lower().eq("true").astype(int)
    out = merged.rename(columns={"histology_abbreviation": "group"})[["sample", "label", "group"]]
    return out.drop_duplicates("sample")


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        sys.exit(__doc__)
    df = build_hrd_labels(argv[0], argv[1])
    df.to_csv(argv[2], sep="\t", index=False)
    print(f"wrote {len(df)} labelled tumours ({df.label.sum()} HRD+) to {argv[2]}")


if __name__ == "__main__":
    main(sys.argv[1:])
