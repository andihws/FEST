"""FEST LightningModule: peaks <-> MAGMa-selected fragment embeddings."""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from fest.constants import PRECURSOR_INTENSITY
from fest.models.layers import pad_groups
from fest.models.molecule import AtomGCN, FragmentEncoder
from fest.models.scoring import contrastive_loss, maxsim, paired_scores, peak_fragment_loss
from fest.models.spectrum import PeakEncoder


def atom_feature_dim(p) -> int:
    from fest.data.molecules import MolToGraph

    return MolToGraph(p["atom_feature"], p["bond_feature"])("CC").ndata["h"].shape[1]


class FEST(pl.LightningModule):
    def __init__(self, **params):
        super().__init__()
        self.save_hyperparameters(params)
        p = self.hparams
        if p["peak_dims"][-1] != p["embed_dim"]:
            raise ValueError("peak_dims[-1] must equal embed_dim")
        self.peak_enc = PeakEncoder(p)
        self.gcn = AtomGCN(p, p["atom_in_dim"] or atom_feature_dim(p))
        self.frag_enc = FragmentEncoder(p, self.gcn)
        self.results = defaultdict(lambda: defaultdict(list))

    # ---------- encoding ----------
    def encode(self, batch):
        peaks, pmask = self.peak_enc(batch["peaks"])
        frag = self.frag_enc(batch)
        B = peaks.shape[0]
        fmol = batch["frag_mol"]
        rows, rmask = pad_groups(frag, fmol, B)
        fid, _ = pad_groups(torch.arange(fmol.numel(), device=frag.device), fmol, B, fill=0)
        return peaks, pmask, rows, rmask, fid

    def peak_weights(self, batch, pmask):
        mode = self.hparams["peak_weighting"]
        if mode == "uniform":
            return None
        if mode == "intensity":
            if not self.hparams["add_intensity"]:
                raise ValueError("peak_weighting=intensity needs add_intensity")
            w = batch["peaks"][..., -1].clamp(min=0)
            return w.masked_fill(~pmask, 0)
        raise ValueError("peak_weighting must be uniform/intensity")

    # ---------- training ----------
    def step(self, batch, stage):
        p = self.hparams
        peaks, pmask, rows, rmask, fid = self.encode(batch)
        allowed_f = batch["frag_allowed"]                    # (B, F)
        allowed = allowed_f[:, fid] & rmask[None]             # (B, B, R)
        s_p, s_r = maxsim(peaks, pmask, rows, allowed, self.peak_weights(batch, pmask),
                          p["empty_score"])
        contr = contrastive_loss(s_p, s_r, p["contr_temp"], p["score_mode"])
        loss = contr
        logs = {"contr_loss": contr}
        if p["aux_weight"] > 0:
            aux = self.aux_loss(batch, peaks, rows, rmask, fid, allowed)
            loss = loss + p["aux_weight"] * aux
            logs["aux_loss"] = aux
        logs["loss"] = loss
        n = len(batch["identifier"])
        for k, v in logs.items():
            self.log(f"{stage}_{k}", v, batch_size=n, on_epoch=True, on_step=False,
                     prog_bar=(k == "loss"), sync_dist=True)
        return loss

    def aux_loss(self, batch, peaks, rows, rmask, fid, allowed):
        """Peak -> MAGMa-assigned fragments of its own molecule."""
        p = self.hparams
        B, P, R = peaks.shape[0], peaks.shape[1], rows.shape[1]
        fp = batch["frag_pos"]                                # (3, K): frag, peak, rank
        if p["aux_positive"] == "best":
            fp = fp[:, fp[2] == 0]
        elif p["aux_positive"] != "topk":
            raise ValueError("aux_positive must be topk/best")
        # global fragment -> (molecule, slot)
        slot = torch.empty_like(batch["frag_mol"])
        b_idx, r_idx = torch.nonzero(rmask, as_tuple=True)
        slot[fid[b_idx, r_idx]] = r_idx
        mol = batch["frag_mol"][fp[0]]
        pos = torch.zeros(B, P, R, dtype=torch.bool, device=rows.device)
        pos[mol, fp[1], slot[fp[0]]] = True
        if p["aux_candidates"] == "own_rows":
            cand = rmask
        elif p["aux_candidates"] == "own_selected":
            ar = torch.arange(B, device=rows.device)
            cand = allowed[ar, ar]
        else:
            raise ValueError("aux_candidates must be own_rows/own_selected")
        if not p["aux_use_precursor"] and p["add_intensity"]:
            prec = (batch["peaks"][..., -1] - PRECURSOR_INTENSITY).abs() < 1e-4
            pos = pos & ~prec[..., None]
        temp = p["aux_temp"] or p["contr_temp"]
        return peak_fragment_loss(peaks, rows, cand, pos, temp)

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams["lr"],
                                weight_decay=self.hparams["weight_decay"])

    # ---------- retrieval test ----------
    def test_step(self, batch, batch_idx):
        p = self.hparams
        peaks, pmask, rows, rmask, fid = self.encode(batch)
        B = peaks.shape[0]
        ar = torch.arange(B, device=rows.device)
        own = batch["frag_allowed"][ar[:, None], fid] & rmask  # (B, R)
        scores = paired_scores(peaks, pmask, rows, own, self.peak_weights(batch, pmask),
                               p["score_mode"], p["empty_score"])
        for ident, cand, s, lab in zip(batch["identifier"], batch["smiles"],
                                       scores.float().cpu().tolist(), batch["label"].tolist()):
            r = self.results[ident]
            r["candidates"].append(cand)
            r["scores"].append(s)
            r["labels"].append(lab)

    def on_test_epoch_end(self):
        df = pd.DataFrame.from_dict(self.results, orient="index").reset_index()
        df = df.rename(columns={"index": "identifier"})

        def rank(row):
            if not any(row["labels"]):
                return -1
            s = np.asarray(row["scores"])
            return int(np.count_nonzero(s >= s[np.asarray(row["labels"])][0]))

        df["rank"] = df.apply(rank, axis=1)
        path = self.hparams["result_pth"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_pickle(path)
        ok = df["rank"] > 0
        msg = ", ".join(f"rank@{k} {100 * (df.loc[ok, 'rank'] <= k).mean():.2f}" for k in (1, 5, 20))
        print(f"[FEST] wrote {path} ({len(df)} spectra; {msg})")
