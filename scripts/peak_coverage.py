"""How many peaks can FastMAGMa fragments explain? (no GPU needed)

For sampled spectra, reports the % of non-precursor peaks explained by
the true molecule's fragments at each depth, and the same for a random
same-mass decoy candidate (shows how much selection alone separates
true from decoy).

python scripts/peak_coverage.py --config configs/fest_magma.yaml --n 500 --depths 1 2 3
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from rdkit import RDLogger

from fest.config import load_config
from fest.data.spectra import spectrum_peaks
from fest.fragments.library import enumerate_fragments
from fest.fragments.matching import explain, peak_items


def stats(mf, items_j, peaks_j, topk):
    own = [p for _, _, p, prec in peaks_j if not prec]
    if mf is None or not own:
        return None
    sel, _, hits = explain(mf, items_j, topk)
    got = {p for _, _, p, _ in hits} & set(own)
    return len(got) / len(own), len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fold", default="train")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")
    p = load_config(a.config, a.set)
    df = pd.read_csv(p["dataset_pth"], sep="\t")
    df = df[df["fold"] == a.fold].sample(n=min(a.n, (df["fold"] == a.fold).sum()), random_state=a.seed)
    cands = {}
    if p.get("candidates_pth") and os.path.exists(p["candidates_pth"]):
        with open(p["candidates_pth"]) as f:
            cands = json.load(f)
    rng = random.Random(a.seed)

    rows = []
    for r in df.itertuples():
        spec = spectrum_peaks(r.identifier, r.formula, r.precursor_mz, p)
        peaks, _ = peak_items(spec[None], [len(spec)], True, p["select_min_intensity"])
        items = {}
        for key, h, pk, _ in peaks[0]:
            items.setdefault(key, []).append((0, pk, h))
        pool = [c for c in cands.get(r.smiles, []) if c != r.smiles and "." not in c]
        decoy = rng.choice(pool) if pool else None
        for d in a.depths:
            kw = dict(depth=d, max_h_transfer=p["frag_max_h_transfer"], cost=p["frag_cost"],
                      per_formula=p["frag_per_formula"], min_atoms=p["frag_min_atoms"],
                      depth_limits=[])
            t = time.time()
            mf = enumerate_fragments(r.smiles, **kw)
            dt = time.time() - t
            st = stats(mf, items, peaks[0], p["frag_topk"])
            if st is None:
                continue
            row = dict(depth=d, true_explained=st[0], true_rows=st[1], sec=dt,
                       n_frags=mf.n_frags)
            if decoy:
                sd = stats(enumerate_fragments(decoy, **kw), items, peaks[0], p["frag_topk"])
                if sd:
                    row.update(decoy_explained=sd[0], decoy_rows=sd[1])
            rows.append(row)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    summary = out.groupby("depth").agg(["mean", "median"]).round(3)
    print(f"{len(df)} {a.fold} spectra, topk={p['frag_topk']}, per_formula={p['frag_per_formula']}")
    print("explained = fraction of non-precursor peaks with >=1 matching fragment")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
