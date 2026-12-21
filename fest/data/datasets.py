"""MassSpecGym datasets, collate, and Lightning data modules."""
from __future__ import annotations

import json
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fest.constants import PAD_VALUE
from fest.data.molecules import MolToGraph
from fest.data.spectra import spectrum_peaks


def ranked_targets(params, df) -> set:
    """Target molecules ranked at test time: test_fold, optionally sampled."""
    smiles = sorted(set(df.loc[df["fold"] == params["test_fold"], "smiles"]))
    n = params.get("test_sample_mols")
    if n and n < len(smiles):
        rng = np.random.default_rng(params["test_sample_seed"])
        smiles = rng.choice(smiles, size=n, replace=False).tolist()
    return set(smiles)


class SpectraTable:
    """MassSpecGym rows of the requested folds, with peak tensors."""

    def __init__(self, params, folds, ranked=False):
        df = pd.read_csv(params["dataset_pth"], sep="\t")
        if ranked:
            # only the molecules being ranked
            df = df[df["smiles"].isin(ranked_targets(params, df))]
        if params.get("max_spectra"):
            df = df.groupby("fold", group_keys=False).head(params["max_spectra"])
        self.df = df[df["fold"].isin(folds)].reset_index(drop=True)
        print(f"[FEST] {len(self.df)} spectra in folds {folds}")
        self.peaks = [
            spectrum_peaks(r.identifier, r.formula, r.precursor_mz, params)
            for r in tqdm(self.df.itertuples(), total=len(self.df), desc="peaks")
        ]


class GraphCache:
    """Per-worker LRU of SMILES -> DGL graph (None if invalid)."""

    def __init__(self, featurizer, size):
        self.f, self.size, self.d = featurizer, size, OrderedDict()

    def __call__(self, smiles):
        if smiles in self.d:
            self.d.move_to_end(smiles)
            return self.d[smiles]
        try:
            g = self.f(smiles)
        except Exception:
            g = None
        self.d[smiles] = g
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return g


class MoleculeDataset(Dataset):
    """One item per unique molecule; cycles its spectra (as FLARE)."""

    def __init__(self, table: SpectraTable, fold: str, graphs: GraphCache):
        self.t, self.graphs = table, graphs
        rows = table.df.index[table.df["fold"] == fold]
        self.by_smiles = table.df.loc[rows].groupby("smiles").indices
        self.by_smiles = {s: rows[ix] for s, ix in self.by_smiles.items()}
        self.smiles = list(self.by_smiles)
        self.counter = defaultdict(int)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        s = self.smiles[i]
        ids = self.by_smiles[s]
        r = ids[self.counter[s] % len(ids)]
        self.counter[s] += 1
        return {"identifier": self.t.df.at[r, "identifier"], "peaks": self.t.peaks[r],
                "smiles": s, "graph": self.graphs(s)}


class CandidateDataset(Dataset):
    """Test spectra x their retrieval candidates (as FLARE)."""

    def __init__(self, table: SpectraTable, candidates_pth: str, graphs: GraphCache, fold="test"):
        self.t, self.graphs = table, graphs
        with open(candidates_pth) as f:
            cands = json.load(f)
        dropped = 0
        clean = {}
        for k, lst in cands.items():
            keep = [c for c in lst if isinstance(c, str) and c and "." not in c]
            dropped += len(lst) - len(keep)
            clean[k] = keep
        if dropped:
            print(f"[FEST] dropped {dropped} empty/multi-component candidates")
        self.items = []
        df = table.df
        for r in df.index[df["fold"] == fold]:
            target = df.at[r, "smiles"]
            lst = clean.get(target, [])
            if not lst:
                continue
            self.items.extend((r, c, c == target) for c in lst)
        print(f"[FEST] {len(self.items)} spectrum-candidate pairs")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, c, label = self.items[i]
        return {"identifier": self.t.df.at[r, "identifier"], "peaks": self.t.peaks[r],
                "smiles": c, "graph": self.graphs(c), "label": label}


class Collator:
    """Batch graphs/peaks, then attach MAGMa-selected fragments."""

    def __init__(self, batcher, train: bool, stage: str, test: bool = False):
        self.batcher, self.train, self.stage, self.test = batcher, train, stage, test

    def __call__(self, batch):
        import dgl

        batch = [b for b in batch if b["graph"] is not None]
        if not batch:
            raise ValueError("all molecules in this batch failed featurization")
        n_nodes = [b["graph"].num_nodes() for b in batch]
        out = {
            "graph": dgl.batch([b["graph"] for b in batch]),
            "n_nodes": n_nodes,
            "peaks": pad_sequence([b["peaks"] for b in batch], batch_first=True,
                                  padding_value=PAD_VALUE),
            "n_peaks": [len(b["peaks"]) for b in batch],
            "identifier": [b["identifier"] for b in batch],
            "smiles": [b["smiles"] for b in batch],
        }
        if self.test:
            out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.bool)
        out.update(self.batcher(out["smiles"], n_nodes, out["peaks"], out["n_peaks"],
                                train=self.train, stage=self.stage))
        return out


def _loader(ds, params, collate, shuffle, batch_size=None):
    nw = params["num_workers"]
    return DataLoader(ds, batch_size=batch_size or params["batch_size"], shuffle=shuffle,
                      num_workers=nw, persistent_workers=nw > 0, collate_fn=collate,
                      drop_last=False)


class TrainDataModule(pl.LightningDataModule):
    def __init__(self, params, batcher):
        super().__init__()
        self.p, self.batcher = params, batcher

    def setup(self, stage=None):
        if hasattr(self, "train_ds"):
            return
        table = SpectraTable(self.p, ["train", "val"])
        graphs = GraphCache(MolToGraph(self.p["atom_feature"], self.p["bond_feature"]),
                            self.p["graph_cache_size"])
        self.train_ds = MoleculeDataset(table, "train", graphs)
        self.val_ds = MoleculeDataset(table, "val", graphs)
        print(f"[FEST] molecules: train {len(self.train_ds)}, val {len(self.val_ds)}")

    def train_dataloader(self):
        return _loader(self.train_ds, self.p, Collator(self.batcher, True, "train"), True)

    def val_dataloader(self):
        # val uses training-style pairing
        return _loader(self.val_ds, self.p, Collator(self.batcher, True, "val"), False)


class TestDataModule(pl.LightningDataModule):
    def __init__(self, params, batcher):
        super().__init__()
        self.p, self.batcher = params, batcher

    def setup(self, stage=None):
        if hasattr(self, "test_ds"):
            return
        fold = self.p["test_fold"]
        table = SpectraTable(self.p, [fold], ranked=True)
        graphs = GraphCache(MolToGraph(self.p["atom_feature"], self.p["bond_feature"]),
                            self.p["graph_cache_size"])
        self.test_ds = CandidateDataset(table, self.p["candidates_pth"], graphs, fold=fold)

    def test_dataloader(self):
        return _loader(self.test_ds, self.p, Collator(self.batcher, False, "test", test=True),
                       False, self.p["test_batch_size"])
