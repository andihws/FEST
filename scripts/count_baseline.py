"""No-learning baseline: rank candidates by MAGMa-explained peak count.

Same matching rule as FEST: a peak is explained when a candidate
fragment has its heavy formula and an H range containing its H count.
Writes two result pickles in FLARE format:
  count       score = number of explained peaks
  count_cost  same, ties broken by lower summed MAGMa cost
Remaining ties are broken in a seeded random order that never looks at
the label. The summary also gives the exact expected rank@k over random
tie orders, and the pessimistic / optimistic bounds.

python scripts/count_baseline.py --config configs/fest_magma.yaml --workers 16
"""
import argparse
import gc
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import tqdm

from fest.config import load_config
from fest.data.datasets import SpectraTable
from fest.fragments.library import FragmentLibrary
from fest.fragments.matching import peak_items

VARIANTS = ("count", "count_cost")
KS = (1, 5, 20)
LIB = None
H_PENALTY = 0.0


def match_peaks(mf, peaks, h_penalty=0.0):
    """(peaks explained, summed cheapest cost) of one candidate."""
    n, total = 0, 0.0
    for key, h in peaks:
        se = mf.groups.get(key)
        if se is None:
            continue
        best = None
        for r in range(*se):
            if mf.h_min[r] <= h <= mf.h_max[r]:
                c = float(mf.cost[r]) + h_penalty * abs(h - int(mf.h_nat[r]))
                best = c if best is None else min(best, c)
        if best is not None:
            n += 1
            total += best
    return n, round(total, 6)


def sort_keys(n, cost, variant):
    """Lexicographic keys, best first (lower is better)."""
    n = np.asarray(n, dtype=np.int64)
    if variant == "count":
        return (-n,)
    return (-n, np.asarray(cost, dtype=np.float64))


def tie_stats(keys, labels):
    """(candidates strictly better, candidates tied incl. target)."""
    lab = np.asarray(labels, dtype=bool)
    if not lab.any():
        return None
    t = int(np.flatnonzero(lab)[0])
    better = np.zeros(len(lab), dtype=bool)
    equal = np.ones(len(lab), dtype=bool)
    for k in keys:
        better |= equal & (k < k[t])
        equal &= k == k[t]
    return int(better.sum()), int(equal.sum())


def ordered_scores(keys, seed, ident):
    """Distinct scores (higher = better), seeded label-blind tie order."""
    m = len(keys[0])
    u = np.random.default_rng(zlib.crc32(f"{seed}:{ident}".encode())).random(m)
    order = np.lexsort((u,) + tuple(reversed(keys)))
    s = np.empty(m)
    s[order] = np.arange(m, 0, -1, dtype=float)
    return s


def _init(params):
    global LIB, H_PENALTY
    RDLogger.DisableLog("rdApp.*")
    LIB = FragmentLibrary.from_params(dict(params, frag_cache_size=1000))
    H_PENALTY = params["frag_h_penalty"]


def _score_target(job):
    target, cands, specs = job
    before = LIB.n_enumerated
    keep, n_mat, c_mat = [], [], []
    for c in cands:
        mol = Chem.MolFromSmiles(c)
        # FEST's graph featurizer fails on these
        if mol is None or mol.GetNumBonds() == 0:
            continue
        mf = LIB.get(c)
        if mf is None:
            continue
        keep.append(c)
        res = [match_peaks(mf, peaks, H_PENALTY) for _, _, peaks in specs]
        n_mat.append([r[0] for r in res])
        c_mat.append([r[1] for r in res])
    if not keep:
        # FEST has no pairs for these
        return [], len(cands), LIB.n_enumerated - before
    labels = [c == target for c in keep]
    out = []
    for j, (row, ident, _) in enumerate(specs):
        out.append((row, ident, keep, labels, [x[j] for x in n_mat], [x[j] for x in c_mat]))
    return out, len(cands) - len(keep), LIB.n_enumerated - before


def load_jobs(p):
    """Test spectra grouped by target, with cleaned candidate lists."""
    table = SpectraTable(p, [p["test_fold"]], ranked=True)
    df = table.df
    by_target, warned = {}, False
    for r in df.index[df["fold"] == p["test_fold"]]:
        items, err = peak_items(table.peaks[r][None], [len(table.peaks[r])],
                                p["select_use_precursor"], p["select_min_intensity"])
        if err > 1e-2 and not warned:
            print(f"[FEST] WARNING peak counts not integral (max err {err:.3f})")
            warned = True
        peaks = [(key, h) for key, h, _, _ in items[0]]
        by_target.setdefault(df.at[r, "smiles"], []).append((int(r), df.at[r, "identifier"], peaks))
    with open(p["candidates_pth"]) as f:
        cands = json.load(f)
    jobs, no_cands = [], 0
    for target, specs in by_target.items():
        # same filter as CandidateDataset
        lst = [c for c in cands.get(target, []) if isinstance(c, str) and c and "." not in c]
        if lst:
            jobs.append((target, lst, specs))
        else:
            no_cands += len(specs)
    del cands
    gc.collect()
    jobs.sort(key=lambda j: -len(j[1]) * len(j[2]))
    print(f"[FEST] {sum(len(j[2]) for j in jobs)} {p['test_fold']} spectra, {len(jobs)} targets, "
          f"{sum(len(j[1]) for j in jobs)} candidates; {no_cands} spectra without candidates")
    return jobs


def summarize(name, ranks, stats):
    """Lines: tie-order draw, expected over tie orders, bounds."""
    ranks = np.asarray(ranks)
    lines = [f"{name}: n={len(ranks)}"]
    for k in KS:
        exp, pes, opt = [], [], []
        for st in stats:
            # no target: evaluate.py counts a hit
            better, tied = st if st is not None else (0, 1)
            exp.append(min(max((k - better) / tied, 0.0), 1.0))
            pes.append(float(better + tied <= k))
            opt.append(float(better + 1 <= k))
        lines.append(f"  rank@{k}: this draw {100 * (ranks <= k).mean():.2f} | expected over tie "
                     f"orders {100 * np.mean(exp):.2f} | pessimistic {100 * np.mean(pes):.2f} | "
                     f"optimistic {100 * np.mean(opt):.2f}")
    tied = [st[1] for st in stats if st is not None]
    if tied:
        lines.append(f"  target tied with: median {np.median(tied):.0f}, mean {np.mean(tied):.1f} "
                     f"candidates (incl. itself)")
    missing = sum(st is None for st in stats)
    if missing:
        lines.append(f"  {missing} spectra without their target (rank -1, counted as hits as in evaluate.py)")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides: key=value")
    ap.add_argument("--out_dir", default=None, help="default <experiment_root>/count_baseline")
    ap.add_argument("--workers", type=int, default=8, help="1 = no subprocesses")
    ap.add_argument("--seed", type=int, default=0, help="tie-order seed")
    ap.add_argument("--allow_no_db", action="store_true",
                    help="run without a fragment store (very slow at depth 3)")
    a = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")
    p = load_config(a.config, a.set)
    db = p.get("frag_db_path")
    if p["frag_depth"] >= 3 and not (db and os.path.exists(db)) and not a.allow_no_db:
        sys.exit(f"[FEST] fragment store {db} not found. Run scripts/precompute_fragments.py "
                 "--what all first, or pass --allow_no_db.")
    check = FragmentLibrary.from_params(p)
    if check._open_db() is not None:  # fails early on signature mismatch
        check._db.close()
    out_dir = Path(a.out_dir or Path(p["experiment_root"]) / "count_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = load_jobs(p)
    rows, dropped, enumerated = [], 0, 0
    pool = Pool(a.workers, initializer=_init, initargs=(p,)) if a.workers > 1 else None
    if pool is None:
        _init(p)
    results = pool.imap_unordered(_score_target, jobs) if pool else map(_score_target, jobs)
    for out, d, e in tqdm(results, total=len(jobs), desc="targets", mininterval=30):
        rows.extend(out)
        dropped += d
        enumerated += e
    if pool:
        pool.close()
        pool.join()
    rows.sort(key=lambda r: r[0])
    print(f"[FEST] dropped {dropped} unparsable or bond-less candidate entries; "
          f"{enumerated} molecules enumerated on the fly (not in the store)")

    summary = [f"config {a.config} (frag_topk not used); select_use_precursor="
               f"{p['select_use_precursor']}, select_min_intensity={p['select_min_intensity']}, "
               f"frag_h_penalty={p['frag_h_penalty']}, tie seed {a.seed}"]
    for v in VARIANTS:
        recs, stats = [], []
        for _, ident, cands, labels, n, cost in rows:
            keys = sort_keys(n, cost, v)
            s = ordered_scores(keys, a.seed, ident)
            st = tie_stats(keys, labels)
            stats.append(st)
            rank = -1 if st is None else int(np.count_nonzero(s >= s[np.asarray(labels, dtype=bool)][0]))
            recs.append(dict(identifier=ident, candidates=cands, scores=s.tolist(), labels=labels,
                             rank=rank, n_explained=n, cost=cost))
        df = pd.DataFrame(recs)
        path = out_dir / f"result_{v}_{p['test_name']}.pkl"
        df.to_pickle(path)
        summary += summarize(v, df["rank"], stats)
        print(f"[FEST] wrote {path}")
    text = "\n".join(summary) + "\n"
    (out_dir / f"summary_{p['test_name']}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
