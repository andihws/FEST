"""Train FEST from scratch.

python scripts/train.py --config configs/fest_magma.yaml [--set key=value ...]
python scripts/train.py --config configs/fest_magma.yaml --resume   # after a time-out
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from rdkit import RDLogger

from fest.config import experiment_dir, load_config
from fest.data.datasets import TrainDataModule
from fest.fragments.library import FragmentLibrary
from fest.fragments.matching import FragmentBatcher
from fest.models.fest import FEST

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides: key=value")
    ap.add_argument("--resume", action="store_true", help="continue from <experiment>/last.ckpt")
    args = ap.parse_args()
    p = load_config(args.config, args.set)
    monitors = ["val_contr_loss", "val_loss"] + (["val_aux_loss"] if p["aux_weight"] > 0 else [])
    if p["monitor"] not in monitors:
        sys.exit(f"[FEST] monitor must be one of {monitors}")
    pl.seed_everything(p["seed"])

    exp = experiment_dir(p)
    exp.mkdir(parents=True, exist_ok=True)
    ckpt = None
    if args.resume:
        ckpt = exp / "last.ckpt"
        if not ckpt.exists():
            sys.exit(f"[FEST] --resume: {ckpt} not found")
        saved = exp / "config.yaml"
        if saved.exists() and yaml.safe_load(saved.read_text()) != p:
            print("[FEST] WARNING config differs from the saved config.yaml; using the new one")
        print(f"[FEST] resuming from {ckpt}")
    with open(exp / "config.yaml", "w") as f:
        yaml.safe_dump(p, f, sort_keys=False)
    print(f"[FEST] experiment dir: {exp}")

    batcher = FragmentBatcher(FragmentLibrary.from_params(p), p)
    data = TrainDataModule(p, batcher)
    model = FEST(**p)

    mon = p["monitor"]
    callbacks = [
        ModelCheckpoint(dirpath=exp, monitor=mon, mode="min", save_top_k=1,
                        filename="best-{epoch}-{" + mon + ":.3f}", save_last=True),
    ]
    # Lightning deletes an existing metrics.csv
    version = "logs"
    if ckpt is not None:
        k = 1
        while (exp / f"logs_resume{k}").exists():
            k += 1
        version = f"logs_resume{k}"
    loggers = [pl.loggers.CSVLogger(save_dir=str(exp), name="", version=version)]
    try:
        loggers.append(pl.loggers.TensorBoardLogger(save_dir=str(exp), name="", version="tb"))
    except Exception:
        pass
    trainer = pl.Trainer(
        accelerator=p["accelerator"], devices=p["devices"], max_epochs=p["max_epochs"],
        logger=loggers, callbacks=callbacks, log_every_n_steps=p["log_every_n_steps"],
        gradient_clip_val=p["grad_clip"] or None, default_root_dir=str(exp),
        limit_train_batches=p["limit_train_batches"] or 1.0,
        limit_val_batches=p["limit_val_batches"] or 1.0,
    )
    if ckpt is None:
        trainer.validate(model, datamodule=data)
    trainer.fit(model, datamodule=data, ckpt_path=None if ckpt is None else str(ckpt))
    print(f"[FEST] done. best: {callbacks[0].best_model_path}")


if __name__ == "__main__":
    main()
