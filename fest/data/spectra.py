"""Spectrum -> per-peak formula vectors (FLARE's SpecFormula view)."""
from __future__ import annotations

import json
import os
import re

import numpy as np
import torch

from fest.constants import ELEMENTS, FORMULA_NORM, PRECURSOR_INTENSITY

_FORMULA_RE = re.compile(r"([A-Z][a-z]*)([0-9]*)")
_POS = {e: i for i, e in enumerate(ELEMENTS)}


def formula_counts(formula: str) -> np.ndarray:
    """Formula string -> element counts in ELEMENTS order."""
    vec = np.zeros(len(ELEMENTS))
    try:
        for elem, ct in _FORMULA_RE.findall(formula):
            if elem in _POS:
                vec[_POS[elem]] += 1 if ct == "" else int(ct)
    except TypeError:
        pass
    return vec


def load_mist(path: str, formula: str, precursor_mz: float):
    """MIST subformula JSON -> (mzs, formulas, intensities); None if bad."""
    try:
        with open(path) as f:
            data = json.load(f)
        tbl = data["output_tbl"]
        mzs = np.array(tbl["mz"], dtype=float)
        forms = np.array(tbl["formula"])
        ints = np.array(tbl["ms2_inten"], dtype=float)
    except Exception:
        return None
    # precursor peak gets fixed intensity
    if formula not in forms:
        mzs = np.concatenate([mzs, [precursor_mz]])
        forms = np.concatenate([forms, [formula]])
        ints = np.concatenate([ints, [PRECURSOR_INTENSITY]])
    else:
        ints[np.where(forms == formula)[0][0]] = PRECURSOR_INTENSITY
    order = mzs.argsort()
    return mzs[order], forms[order], ints[order]


def load_sirius(path: str):
    try:
        with open(path) as f:
            data = json.load(f)
        frags = data["fragments"]
        mzs = np.array([e["mz"] for e in frags], dtype=float)
        forms = np.array([e["molecularFormula"] for e in frags])
        ints = np.array([e["relativeIntensity"] for e in frags], dtype=float)
        ints[forms == data["molecularFormula"]] = PRECURSOR_INTENSITY
    except Exception:
        return None
    order = mzs.argsort()
    return mzs[order], forms[order], ints[order]


def featurize(mzs, forms, ints, max_mz: float, add_intensity: bool = True) -> torch.Tensor:
    """(n_peaks, 14 [+1]) float32: counts / FORMULA_NORM, intensity."""
    keep = np.where(np.asarray(mzs) <= max_mz)[0]
    forms = np.asarray(forms)[keep]
    x = np.stack([formula_counts(f) for f in forms]) if len(forms) else np.zeros((0, len(ELEMENTS)))
    x = x / np.asarray(FORMULA_NORM)
    if add_intensity:
        x = np.concatenate([x, np.asarray(ints, dtype=float)[keep].reshape(-1, 1)], axis=1)
    return torch.from_numpy(x.astype(np.float32))


def spectrum_peaks(spec_id, formula, precursor_mz, params) -> torch.Tensor:
    """Peak tensor for one spectrum; precursor-only fallback."""
    path = os.path.join(params["subformula_dir"], f"{spec_id}.json")
    if params["formula_source"] == "sirius":
        out = load_sirius(path)
    else:
        out = load_mist(path, formula, precursor_mz)
    if out is None:
        # same fallback as FLARE
        out = (np.array([float(precursor_mz)]), np.array([formula]), np.array([1.0]))
    return featurize(*out, max_mz=params["max_mz"], add_intensity=params["add_intensity"])
