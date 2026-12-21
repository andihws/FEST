"""Per-fragment descriptor vectors (chemistry side information)."""
from __future__ import annotations

import numpy as np

from fest.constants import HEAVY_ELEMENTS, MONO_MASS

FEATURE_GROUPS = {
    "formula": len(HEAVY_ELEMENTS),  # heavy-atom counts
    "hydrogen": 2,                   # natural H, H range width
    "cost": 3,                       # depth, bonds cut, MAGMa cut score
    "size": 1,                       # fraction of parent atoms
    "mass": 1,                       # monoisotopic mass (natural H)
}
_HEAVY_MASS = np.array([MONO_MASS[e] for e in HEAVY_ELEMENTS])


def feature_dim(groups) -> int:
    """Selected groups plus one 'is intact molecule' flag."""
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise ValueError(f"unknown frag_features group {g}; options {list(FEATURE_GROUPS)}")
    return sum(FEATURE_GROUPS[g] for g in groups) + 1


def fragment_features(mf, rows, groups) -> np.ndarray:
    """(len(rows), feature_dim) float32 for fragment rows of one molecule."""
    rows = np.asarray(rows, dtype=np.int64)
    heavy = np.stack([np.frombuffer(mf.keys[g], dtype=np.uint8) for g in mf.gid[rows]]).astype(float) \
        if len(rows) else np.zeros((0, len(HEAVY_ELEMENTS)))
    size = (mf.atom_ptr[rows + 1] - mf.atom_ptr[rows]).astype(float)
    cols = []
    for g in groups:
        if g == "formula":
            cols.append(np.log1p(heavy) / 4)
        elif g == "hydrogen":
            cols.append(np.log1p(mf.h_nat[rows].astype(float))[:, None] / 4)
            cols.append((mf.h_max[rows] - mf.h_min[rows]).astype(float)[:, None] / 8)
        elif g == "cost":
            cols.append(mf.depth[rows].astype(float)[:, None] / 3)
            cols.append(mf.cut_bonds[rows].astype(float)[:, None] / 5)
            cols.append(mf.cut_score[rows].astype(float)[:, None] / 10)
        elif g == "size":
            cols.append((size / max(mf.n_atoms, 1))[:, None])
        elif g == "mass":
            m = heavy @ _HEAVY_MASS + mf.h_nat[rows] * MONO_MASS["H"]
            cols.append((m / 1000.0)[:, None])
    cols.append((rows == mf.whole).astype(float)[:, None])
    return np.concatenate(cols, axis=1).astype(np.float32)
