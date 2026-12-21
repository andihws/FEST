"""MAGMa-style peak -> fragment explanation and batch assembly.

A peak with neutral subformula (heavy atoms X, hydrogens h) is explained
by a fragment whose heavy-atom formula equals X and whose FastMAGMa
hydrogen range [h_min, h_max] contains h. Among those, the `frag_topk`
cheapest by MAGMa bond-break cost are kept (0 = keep all).

Each (spectrum, molecule) pair then uses the intact molecule plus the
cheapest fragments its peaks selected, at most `frag_max_rows` rows, by
the same rule in training (every pair in the batch) and at test.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch

from fest.constants import FORMULA_NORM, PRECURSOR_INTENSITY
from fest.fragments.features import feature_dim, fragment_features
from fest.fragments.library import heavy_key


def peak_items(spec: torch.Tensor, n_peaks, use_precursor=True, min_intensity=0.0):
    """Padded peak tensor -> per spectrum [(heavy key, H, peak idx, is_prec)]."""
    x = spec[..., : len(FORMULA_NORM)].double() * torch.as_tensor(FORMULA_NORM, dtype=torch.float64)
    cnt = x.round()
    err = 0.0
    if spec.numel():
        valid = torch.zeros(spec.shape[:2], dtype=torch.bool)
        for i, n in enumerate(n_peaks):
            valid[i, :n] = True
        if valid.any():
            err = (x - cnt).abs()[valid].max().item()
    cnt = cnt.long().tolist()
    has_int = spec.shape[-1] > len(FORMULA_NORM)
    inten = spec[..., len(FORMULA_NORM)].tolist() if has_int else None
    out = []
    for i, n in enumerate(n_peaks):
        lst = []
        for p in range(n):
            c = cnt[i][p]
            if min(c) < 0:
                continue
            it = inten[i][p] if has_int else 1.0
            prec = has_int and abs(it - PRECURSOR_INTENSITY) < 1e-4
            if (prec and not use_precursor) or (not prec and it < min_intensity):
                continue
            lst.append((heavy_key(c[1:]), c[0], p, prec))
        out.append(lst)
    return out, err


def explain(mf, items, topk=3, h_penalty=0.0):
    """Peaks of one or more spectra vs one molecule's fragments.

    items: {heavy key: [(spectrum i, peak p, H), ...]}
    Returns {row: set(spectra)}, {row: best cost}, [(row, i, p, rank)].
    """
    sel, best, hits = {}, {}, []
    if len(items) < len(mf.groups):
        pairs = ((items[k], mf.groups[k]) for k in items if k in mf.groups)
    else:
        pairs = ((items[k], se) for k, se in mf.groups.items() if k in items)
    for lst, (s, e) in pairs:
        for i, p, h in lst:
            cands = [r for r in range(s, e) if mf.h_min[r] <= h <= mf.h_max[r]]
            if not cands:
                continue
            if h_penalty:
                cands.sort(key=lambda r: mf.cost[r] + h_penalty * abs(h - mf.h_nat[r]))
            if topk and topk > 0:
                cands = cands[:topk]
            for rank, r in enumerate(cands):
                sel.setdefault(r, set()).add(i)
                c = float(mf.cost[r])
                best[r] = min(best.get(r, c), c)
                hits.append((r, i, p, rank))
    return sel, best, hits


class FragmentBatcher:
    """Builds fragment rows, spectrum-row masks and peak labels for a batch."""

    def __init__(self, library, params):
        self.lib = library
        self.topk = params["frag_topk"]
        self.h_penalty = params["frag_h_penalty"]
        self.selection = params["frag_selection"]
        if self.selection not in ("magma", "none"):
            raise ValueError("frag_selection must be 'magma' or 'none'")
        self.train_pairs = params["frag_train_pairs"]
        if self.train_pairs not in ("all", "own"):
            raise ValueError("frag_train_pairs must be 'all' or 'own'")
        self.max_rows = params["frag_max_rows"]
        self.keep_whole = params["frag_keep_whole"]
        self.use_precursor = params["select_use_precursor"]
        self.min_intensity = params["select_min_intensity"]
        self.groups = list(params["frag_features"])
        self.n_feats = feature_dim(self.groups)
        self.stats_every = params["frag_stats_every"]
        self.calls = Counter()
        self.stats = defaultdict(Counter)
        self._warned = False

    def _fallback(self, n):
        """Whole graph as one row when no fragments."""
        f = np.zeros((1, self.n_feats), dtype=np.float32)
        f[0, -1] = 1.0
        return np.arange(n), f

    def __call__(self, smiles, n_nodes, spec, n_peaks, train: bool, stage: str = ""):
        B = len(smiles)
        peaks, err = peak_items(spec, n_peaks, self.use_precursor, self.min_intensity)
        if err > 1e-2 and not self._warned:
            print(f"[FEST] WARNING peak counts not integral (max err {err:.3f})")
            self._warned = True
        pairwise = train and self.train_pairs == "all"
        all_items = {}
        if pairwise:
            for i, lst in enumerate(peaks):
                for key, h, p, _ in lst:
                    all_items.setdefault(key, []).append((i, p, h))

        node_idx, seg, fmol, feats, is_whole = [], [], [], [], []
        allow_i, allow_f, pos = [], [], []
        offset, F = 0, 0
        st = Counter()
        for j in range(B):
            n = n_nodes[j]
            mf = self.lib.get(smiles[j])
            if mf is not None and mf.n_atoms != n:
                st["atom_mismatch"] += 1
                mf = None
            if mf is None:
                atoms, x = self._fallback(n)
                node_idx.extend((atoms + offset).tolist())
                seg.extend([F] * n)
                fmol.append(j)
                feats.append(x)
                is_whole.append(True)
                allow_i.extend(range(B))
                allow_f.extend([F] * B)
                F += 1
                offset += n
                st["fallback"] += 1
                continue

            if pairwise:
                items = all_items
            else:
                items = {}
                for key, h, p, _ in peaks[j]:
                    items.setdefault(key, []).append((j, p, h))
            sel, _, hits = explain(mf, items, self.topk, self.h_penalty)
            users = self._select_rows(mf, sel, j, B, pairwise, st)
            rows = sorted(users, key=lambda r: (r != mf.whole, float(mf.cost[r]), r))
            own = {r for r in rows if j in users[r]}

            local = {}
            for r in rows:
                local[r] = F
                a = mf.atom_set(r).astype(np.int64)
                node_idx.extend((a + offset).tolist())
                seg.extend([F] * len(a))
                fmol.append(j)
                is_whole.append(r == mf.whole)
                allow_i.extend(users[r])
                allow_f.extend([F] * len(users[r]))
                F += 1
            feats.append(fragment_features(mf, rows, self.groups))
            for r, i, p, rank in hits:
                if i == j and r in own:
                    pos.append((local[r], p, rank))

            own_peaks = [p for _, _, p, prec in peaks[j] if not prec]
            explained = {p for r, i, p, _ in hits if i == j and r in own}
            st["peaks"] += len(own_peaks)
            st["explained"] += len(explained & set(own_peaks))
            st["rows"] += len(rows)
            st["own_rows"] += len(own)
            st["mols"] += 1
            offset += n

        allowed = torch.zeros(B, F, dtype=torch.bool)
        if allow_i:
            allowed[torch.tensor(allow_i), torch.tensor(allow_f)] = True
        out = {
            "frag_node_idx": torch.tensor(node_idx, dtype=torch.long),
            "frag_seg": torch.tensor(seg, dtype=torch.long),
            "frag_mol": torch.tensor(fmol, dtype=torch.long),
            "frag_feats": torch.from_numpy(np.concatenate(feats, axis=0)) if feats
            else torch.zeros(0, self.n_feats),
            "frag_allowed": allowed,
            "frag_pos": torch.tensor(pos, dtype=torch.long).reshape(-1, 3).T.contiguous(),
            "frag_is_whole": torch.tensor(is_whole, dtype=torch.bool),
        }
        self._log(stage, st)
        return out

    def _select_rows(self, mf, sel, j, B, pairwise, st):
        """{row: spectra that may use it} for molecule j.

        Each spectrum gets the whole molecule plus its cheapest selected
        rows, at most frag_max_rows in all; the same rule at train and
        test. In pairwise training the union over spectra is encoded.
        """
        everyone = range(B)
        cap = self.max_rows if self.max_rows and self.max_rows > 0 else None
        if self.selection == "none":
            # spectrum-blind: cheapest fragments by cost
            rows = [int(r) for r in np.argsort(mf.cost, kind="stable")
                    if self.keep_whole or int(r) != mf.whole]
            rows = rows[:cap] if cap else rows
            return {r: everyone for r in (rows or [mf.whole])}
        picked = defaultdict(list)
        for r, spectra in sel.items():
            if r != mf.whole:
                for i in spectra:
                    picked[i].append(r)
        room = None if cap is None else max(cap - int(self.keep_whole), 0)
        users = {}
        for i in (everyone if pairwise else [j]):
            lst = sorted(picked.get(i, ()), key=lambda r: (float(mf.cost[r]), r))
            if room is not None and len(lst) > room:
                lst = lst[:room]
                if i == j:
                    st["capped"] += 1
            if self.keep_whole or not lst:
                lst.insert(0, mf.whole)  # always, or as fallback
            for r in lst:
                users.setdefault(r, set()).add(i)
        if not pairwise:
            # test or 'own' mode: all spectra
            users = {r: everyone for r in users}
        return users

    def _log(self, stage, st):
        self.stats[stage].update(st)
        self.calls[stage] += 1
        c = self.calls[stage]
        if c == 1 or (self.stats_every and c % self.stats_every == 0):
            s = self.stats[stage]
            m = max(s["mols"], 1)
            print(f"[FEST frag {stage}] batch {c}: rows/mol {s['rows'] / m:.1f} "
                  f"(own spectrum {s['own_rows'] / m:.1f}, capped {s['capped']}), "
                  f"own peaks explained {s['explained']}/{s['peaks']} "
                  f"({100 * s['explained'] / max(s['peaks'], 1):.1f}%), "
                  f"fallback mols {s['fallback']}, atom mismatches {s['atom_mismatch']}, "
                  f"enumerated {self.lib.n_enumerated}", flush=True)
