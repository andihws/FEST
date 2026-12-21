"""Enumerate FastMAGMa fragments once into a SQLite store.

Needed before testing at depth 3 (713k test candidates); also speeds
up training. Writes on node-local disk, then moves the file to --out,
because SQLite writes on network filesystems are unreliable. Re-running
with an existing --out resumes and only adds missing molecules. The
finished file replaces --out, so never resume into a store that running
jobs read: write a new file (or a copy) instead.

python scripts/precompute_fragments.py --config configs/fest_magma.yaml \
    --what all --out /cluster/scratch/$USER/fest_experiments/frags_d3.sqlite --workers 32
# validation candidates (model selection), separate file:
python scripts/precompute_fragments.py --config configs/fest_magma.yaml --what test \
    --set test_fold=val --out /cluster/scratch/$USER/fest_experiments/frags_d3_val.sqlite
"""
import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from rdkit import RDLogger
from tqdm import tqdm

from fest.config import load_config
from fest.data.datasets import ranked_targets
from fest.fragments.library import FragmentLibrary, enumerate_fragments, to_blob

KW = {}


def _init(kw):
    RDLogger.DisableLog("rdApp.*")
    KW.update(kw)


def _work(smiles):
    try:
        mf = enumerate_fragments(smiles, **KW)
    except Exception:
        mf = None
    return smiles, None if mf is None else to_blob(mf)


def collect(p, what):
    df = pd.read_csv(p["dataset_pth"], sep="\t", usecols=["smiles", "fold"])
    smiles = set()
    if what in ("train", "all"):
        smiles |= set(df.loc[df["fold"].isin(["train", "val"]), "smiles"])
    if what in ("test", "all"):
        with open(p["candidates_pth"]) as f:
            cands = json.load(f)
        # test_fold / test_sample_mols, as test.py
        for s in ranked_targets(p, df):
            smiles |= {c for c in cands.get(s, []) if isinstance(c, str) and c and "." not in c}
    return sorted(smiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--what", choices=["train", "test", "all"], default="all",
                    help="test = candidates of the ranked fold (test_fold)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--tmp_dir", default=os.environ.get("TMPDIR", tempfile.gettempdir()))
    a = ap.parse_args()
    p = load_config(a.config, a.set)
    lib = FragmentLibrary.from_params(p)
    print(f"fragment settings: {lib.signature()}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = os.path.join(a.tmp_dir, f"fest_frags_{os.getpid()}.sqlite")
    if os.path.exists(a.out):
        print(f"resuming from {a.out}")
        shutil.copy2(a.out, tmp)
    db = sqlite3.connect(tmp)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS frags (smiles TEXT PRIMARY KEY, blob BLOB)")
    row = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
    if row and row[0] != lib.signature():
        sys.exit(f"{a.out} was built with {row[0]}, config wants {lib.signature()}")
    db.execute("INSERT OR REPLACE INTO meta VALUES ('signature', ?)", (lib.signature(),))
    db.commit()

    todo = collect(p, a.what)
    have = {r[0] for r in db.execute("SELECT smiles FROM frags")}
    todo = [s for s in todo if s not in have]
    print(f"{len(todo)} molecules to enumerate ({len(have)} already stored), {a.workers} workers")
    t0, n = time.time(), 0
    with Pool(a.workers, initializer=_init, initargs=(lib.kw,)) as pool:
        for s, blob in tqdm(pool.imap_unordered(_work, todo, chunksize=16), total=len(todo),
                            mininterval=60):
            if blob is not None:
                db.execute("INSERT OR REPLACE INTO frags VALUES (?, ?)", (s, blob))
            n += 1
            if n % 20000 == 0:
                db.commit()
    db.commit()
    total = db.execute("SELECT COUNT(*) FROM frags").fetchone()[0]
    db.close()
    shutil.move(tmp, a.out)
    print(f"stored {total} molecules in {a.out} ({os.path.getsize(a.out) / 1e9:.2f} GB) "
          f"in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
