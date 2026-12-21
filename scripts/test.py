"""Rank MassSpecGym test candidates with a trained FEST checkpoint.

python scripts/test.py --config <experiment>/config.yaml --ckpt best|last|<path>
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytorch_lightning as pl
from rdkit import RDLogger

from fest.config import experiment_dir, load_config
from fest.data.datasets import TestDataModule
from fest.fragments.library import FragmentLibrary
from fest.fragments.matching import FragmentBatcher
from fest.models.fest import FEST

RDLogger.DisableLog("rdApp.*")


def find_ckpt(exp, choice):
    if choice == "last":
        path = exp / "last.ckpt"
    elif choice == "best":
        hits = sorted(glob.glob(str(exp / "best-*.ckpt")), key=os.path.getmtime)
        path = hits[-1] if hits else None
    else:
        path = choice
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {choice} in {exp}")
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default="best", help="best, last, or a path")
    ap.add_argument("--set", nargs="*", default=[], help="overrides: key=value")
    ap.add_argument("--allow_no_db", action="store_true",
                    help="run without a fragment store (very slow at depth 3)")
    args = ap.parse_args()
    p = load_config(args.config, args.set)
    db = p.get("frag_db_path")
    if p["frag_depth"] >= 3 and not (db and os.path.exists(db)) and not args.allow_no_db:
        sys.exit(f"[FEST] fragment store {db} not found. Run scripts/precompute_fragments.py "
                 "--what all first (testing 713k candidates without it takes >1 day), "
                 "or pass --allow_no_db.")
    pl.seed_everything(p["seed"])
    exp = experiment_dir(p)
    ckpt = find_ckpt(exp, args.ckpt)
    tag = "best" if args.ckpt == "best" else ("last" if args.ckpt == "last" else "ckpt")
    p["result_pth"] = p["result_pth"] or str(exp / f"result_{tag}_{p['test_name']}.pkl")
    print(f"[FEST] checkpoint {ckpt}\n[FEST] results -> {p['result_pth']}")

    model = FEST.load_from_checkpoint(ckpt, map_location="cpu", **p)
    batcher = FragmentBatcher(FragmentLibrary.from_params(p), p)
    data = TestDataModule(p, batcher)
    trainer = pl.Trainer(accelerator=p["accelerator"], devices=p["devices"], logger=False)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
