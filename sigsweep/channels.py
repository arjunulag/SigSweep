"""Channel layout of the 295-channel multimodal mutation catalog.

The catalog concatenates four standard mutation classifications, the same
layout used in the PCAWG multimodal signature study (SBS96 + ID83 + CNV84 +
SV32). Channel names carry a modality prefix, e.g. ``SBS96:A[C>A]A`` or
``SV32:non-clustered_tds_1-10Kb``.
"""

from __future__ import annotations

BASES = "ACGT"
SBS_TYPES = [("C", "A"), ("C", "G"), ("C", "T"), ("T", "A"), ("T", "C"), ("T", "G")]
CN_SIZES = ["0kb-1kb", "1kb-5kb", "5kb-15kb", "15kb-50kb", "50kb-100kb",
            "100kb-1Mb", "1Mb-6Mb", "6Mb-17Mb", ">17Mb"]
SV_SIZES = ["1-10Kb", "10-100Kb", "100Kb-1Mb", "1Mb-10Mb", ">10Mb"]


def sbs96() -> list[str]:
    return [f"{left}[{ref}>{alt}]{right}"
            for ref, alt in SBS_TYPES for left in BASES for right in BASES]


def id83() -> list[str]:
    names = [f"1:{kind}:{base}:{n}" for kind in ("Del", "Ins") for base in "CT" for n in range(6)]
    names += [f"{size}:{kind}:R:{n}" for kind in ("Del", "Ins") for size in (2, 3, 4, 5) for n in range(6)]
    # Microhomology deletions: a deletion of length L can have 1..L-1 bases of
    # microhomology; the 5+ class allows 1..5.
    names += [f"{size}:Del:M:{mh}" for size in (2, 3, 4, 5)
              for mh in range(1, (size if size < 5 else 6))]
    return names


def cnv84() -> list[str]:
    names = [f"0:homdel:{s}" for s in ("0kb-100kb", "100kb-1Mb", ">1Mb")]
    names += [f"{cn}:LOH:{s}" for cn in ("1", "2", "3-4", "5-8", "9+") for s in CN_SIZES]
    names += [f"{cn}:het:{s}" for cn in ("2", "3-4", "5-8", "9+") for s in CN_SIZES]
    return names


def sv32() -> list[str]:
    names = []
    for cluster in ("clustered", "non-clustered"):
        names += [f"{cluster}_{kind}_{s}" for kind in ("del", "tds", "inv") for s in SV_SIZES]
        names.append(f"{cluster}_trans")
    return names


MODALITIES: dict[str, list[str]] = {
    "SBS96": sbs96(),
    "ID83": id83(),
    "CNV84": cnv84(),
    "SV32": sv32(),
}


def all_channels() -> list[str]:
    return [f"{mod}:{name}" for mod, names in MODALITIES.items() for name in names]


def modality_blocks(channels: list[str]) -> dict[str, tuple[int, int]]:
    """Map each modality prefix to its contiguous ``[start, end)`` row range.

    Channels without a known ``MOD:`` prefix are grouped into one block, ``ALL``.
    """
    blocks: dict[str, list[int]] = {}
    for i, name in enumerate(channels):
        prefix = name.split(":", 1)[0]
        mod = prefix if prefix in MODALITIES else "ALL"
        blocks.setdefault(mod, []).append(i)
    out = {}
    for mod, idx in blocks.items():
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise ValueError(f"channels of modality {mod} are not contiguous")
        out[mod] = (idx[0], idx[-1] + 1)
    return out
