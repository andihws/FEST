"""FastMAGMa fragment library: enumerate, rank by MAGMa cost, cache."""
from __future__ import annotations

import os
import pickle
import sqlite3
import zlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from fest.constants import HEAVY_ELEMENTS

COSTS = ("cut_score", "cut_bonds", "depth", "atoms_removed")


@dataclass
class MolFragments:
    """All kept fragments of one molecule, grouped by heavy formula.

    Within a group, fragments are sorted cheapest first.
    `groups` maps heavy-formula bytes -> (start, end) row slice.
    """

    n_atoms: int
    groups: dict
    keys: list          # heavy-formula bytes per group id
    gid: np.ndarray     # group id per fragment
    cost: np.ndarray    # ranking cost (lower = better)
    h_min: np.ndarray
    h_max: np.ndarray
    h_nat: np.ndarray   # hydrogens attached in the parent
    depth: np.ndarray
    cut_bonds: np.ndarray
    cut_score: np.ndarray
    atom_ptr: np.ndarray
    atoms: np.ndarray
    whole: int          # row index of the intact molecule

    @property
    def n_frags(self) -> int:
        return len(self.cost)

    def atom_set(self, f: int) -> np.ndarray:
        return self.atoms[self.atom_ptr[f]:self.atom_ptr[f + 1]]


def heavy_key(counts) -> bytes:
    """13 heavy-atom counts -> hashable bytes key."""
    return bytes(int(min(c, 255)) for c in counts)


def _primary_cost(f, n_atoms, cost):
    if cost == "cut_score":
        return f["cut_score"]
    if cost == "cut_bonds":
        return f["cut_bonds"]
    if cost == "depth":
        return f["depth"]
    if cost == "atoms_removed":
        return n_atoms - len(f["atom_indices"])
    raise ValueError(f"frag_cost must be one of {COSTS}")


def _whole_only(mol) -> MolFragments:
    """Fallback when FastMAGMa rejects a molecule."""
    n = mol.GetNumAtoms()
    counts = [0] * len(HEAVY_ELEMENTS)
    for a in mol.GetAtoms():
        if a.GetSymbol() in HEAVY_ELEMENTS:
            counts[HEAVY_ELEMENTS.index(a.GetSymbol())] += 1
    h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    one = lambda v, t: np.array([v], dtype=t)
    return MolFragments(
        n_atoms=n, groups={heavy_key(counts): (0, 1)}, keys=[heavy_key(counts)],
        gid=one(0, np.int32), cost=one(0, np.float32), h_min=one(h, np.int16),
        h_max=one(h, np.int16), h_nat=one(h, np.int16), depth=one(0, np.int8),
        cut_bonds=one(0, np.int16), cut_score=one(0, np.int16),
        atom_ptr=np.array([0, n], dtype=np.int32), atoms=np.arange(n, dtype=np.int16), whole=0)


def effective_depth(n_atoms, depth, depth_limits):
    """Cap depth for large molecules: [[max_atoms, depth_cap], ...]."""
    for max_atoms, cap in sorted(depth_limits or []):
        if n_atoms <= max_atoms:
            return min(depth, cap)
    return min(depth, 1) if depth_limits else depth


def enumerate_fragments(smiles, depth=3, max_h_transfer=4, cost="cut_score",
                        per_formula=8, min_atoms=1, depth_limits=()):
    """One molecule -> MolFragments, or None if SMILES unparsable."""
    from fastmagma import fragment_smiles

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    depth = effective_depth(mol.GetNumAtoms(), depth, depth_limits)
    try:
        frags = fragment_smiles(smiles, max_depth=depth, max_h_transfer=max_h_transfer)
    except ValueError:
        return _whole_only(mol)
    if not frags or frags[0]["depth"] != 0:
        return _whole_only(mol)
    n = mol.GetNumAtoms()
    if len(frags[0]["atom_indices"]) != n:
        return _whole_only(mol)
    hyd = [a.GetTotalNumHs() for a in mol.GetAtoms()]

    by_key = {}
    for f in frags:
        if len(f["atom_indices"]) < min_atoms and f["depth"] > 0:
            continue
        if any(e not in HEAVY_ELEMENTS for e in f["heavy_elements"]):
            continue
        key = heavy_key(f["heavy_elements"].get(e, 0) for e in HEAVY_ELEMENTS)
        # tie-break: depth, then cut count
        c = (_primary_cost(f, n, cost), f["depth"], f["cut_bonds"], f["cut_score"])
        by_key.setdefault(key, []).append((c, f))

    rows, groups, keys = [], {}, []
    whole = -1
    for key, lst in by_key.items():
        lst.sort(key=lambda t: t[0])
        lst = lst[:per_formula] if per_formula and per_formula > 0 else lst
        groups[key] = (len(rows), len(rows) + len(lst))
        g = len(keys)
        keys.append(key)
        for c, f in lst:
            if f["depth"] == 0:
                whole = len(rows)
            rows.append((g, c[0] + 1e-3 * c[1] + 1e-5 * c[2], f))
    if whole < 0:
        return _whole_only(mol)

    sizes = [len(f["atom_indices"]) for _, _, f in rows]
    ptr = np.zeros(len(rows) + 1, dtype=np.int32)
    ptr[1:] = np.cumsum(sizes)
    col = lambda name, t: np.array([f[name] for _, _, f in rows], dtype=t)
    return MolFragments(
        n_atoms=n, groups=groups, keys=keys,
        gid=np.array([g for g, _, _ in rows], dtype=np.int32),
        cost=np.array([c for _, c, _ in rows], dtype=np.float32),
        h_min=col("h_min", np.int16), h_max=col("h_max", np.int16),
        h_nat=np.array([sum(hyd[a] for a in f["atom_indices"]) for _, _, f in rows], dtype=np.int16),
        depth=col("depth", np.int8), cut_bonds=col("cut_bonds", np.int16),
        cut_score=col("cut_score", np.int16), atom_ptr=ptr,
        atoms=np.concatenate([np.asarray(f["atom_indices"], dtype=np.int16) for _, _, f in rows]),
        whole=whole)


class FragmentLibrary:
    """Lookup: LRU cache -> optional SQLite store -> enumerate."""

    def __init__(self, depth=3, max_h_transfer=4, cost="cut_score", per_formula=8,
                 min_atoms=1, depth_limits=(), cache_size=50000, db_path=None):
        if cost not in COSTS:
            raise ValueError(f"frag_cost must be one of {COSTS}")
        self.kw = dict(depth=depth, max_h_transfer=max_h_transfer, cost=cost,
                       per_formula=per_formula, min_atoms=min_atoms,
                       depth_limits=[list(x) for x in (depth_limits or [])])
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.db_path = db_path
        self._db = None
        self.n_enumerated = 0

    @classmethod
    def from_params(cls, p):
        return cls(depth=p["frag_depth"], max_h_transfer=p["frag_max_h_transfer"],
                   cost=p["frag_cost"], per_formula=p["frag_per_formula"],
                   min_atoms=p["frag_min_atoms"], depth_limits=p["frag_depth_limits"],
                   cache_size=p["frag_cache_size"], db_path=p.get("frag_db_path"))

    def signature(self) -> str:
        return repr(sorted(self.kw.items()))

    def _open_db(self):
        # one read-only connection per process
        if self._db is None and self.db_path:
            if not os.path.exists(self.db_path):
                print(f"[FEST] WARNING frag_db_path {self.db_path} not found; "
                      "enumerating on the fly (slow at test time)", flush=True)
                self.db_path = None
                return None
            # immutable: no locking on network filesystems
            self._db = sqlite3.connect(f"file:{self.db_path}?mode=ro&immutable=1", uri=True,
                                       check_same_thread=False)
            row = self._db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
            if row is None or row[0] != self.signature():
                raise ValueError(
                    f"frag_db_path {self.db_path} was built with {row and row[0]}, "
                    f"config wants {self.signature()}")
        return self._db

    def _from_db(self, smiles):
        db = self._open_db()
        if db is None:
            return None
        row = db.execute("SELECT blob FROM frags WHERE smiles=?", (smiles,)).fetchone()
        return None if row is None else pickle.loads(zlib.decompress(row[0]))

    def get(self, smiles):
        if smiles in self.cache:
            self.cache.move_to_end(smiles)
            return self.cache[smiles]
        mf = self._from_db(smiles)
        if mf is None:
            mf = enumerate_fragments(smiles, **self.kw)
            self.n_enumerated += 1
        self.cache[smiles] = mf
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return mf


def to_blob(mf: MolFragments) -> bytes:
    return zlib.compress(pickle.dumps(mf, protocol=pickle.HIGHEST_PROTOCOL))
