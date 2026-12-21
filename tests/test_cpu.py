"""CPU checks for FEST. Run: python tests/test_cpu.py

Uses real dgl/dgllife if installed, else small stand-ins, so it also
runs on a laptop without DGL.
"""
import json
import os
import sys
import tempfile
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

try:
    import dgl  # noqa: F401
    import dgllife  # noqa: F401
    REAL_DGL = True
except Exception:
    REAL_DGL = False

if not REAL_DGL:
    class G:
        def __init__(self, src, dst, n):
            self.src, self.dst, self.n, self.ndata = src, dst, n, {}

        def edges(self):
            return self.src, self.dst

        def num_nodes(self):
            return self.n

    def _batch(gs):
        s, d, h, off = [], [], [], 0
        for g in gs:
            s.append(g.src + off); d.append(g.dst + off); h.append(g.ndata["h"]); off += g.n
        out = G(torch.cat(s), torch.cat(d), off)
        out.ndata["h"] = torch.cat(h)
        return out

    sys.modules["dgl"] = types.SimpleNamespace(
        graph=lambda e, num_nodes: G(e[0], e[1], num_nodes), batch=_batch)

    class GCN(nn.Module):
        def __init__(self, in_feats, hidden_feats, batchnorm=None, dropout=None):
            super().__init__()
            dims = [in_feats] + hidden_feats
            self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

        def forward(self, g, h):
            for lin in self.lins:
                agg = torch.zeros_like(h).index_add_(0, g.dst, h[g.src])
                h = F.relu(lin(agg))
            return h

    dl = types.ModuleType("dgllife")
    dl.model = types.SimpleNamespace(GCN=GCN)
    sys.modules["dgllife"] = dl
    sys.modules["dgllife.model"] = dl.model

    import fest.data.molecules as molmod
    import fest.data.datasets as dsmod

    class FakeMolToGraph:
        def __init__(self, *a, **k):
            pass

        def __call__(self, smiles):
            m = Chem.MolFromSmiles(smiles)
            if m is None:
                return None
            n = m.GetNumAtoms()
            s = list(range(n)); d = list(range(n))
            for b in m.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); s += [u, v]; d += [v, u]
            g = G(torch.tensor(s), torch.tensor(d), n)
            g.ndata["h"] = torch.tensor([[a.GetAtomicNum() / 20, a.GetDegree() / 4,
                                          a.GetTotalNumHs() / 4, float(a.GetIsAromatic())]
                                         for a in m.GetAtoms()])
            return g

    molmod.MolToGraph = FakeMolToGraph
    dsmod.MolToGraph = FakeMolToGraph

from fest.config import load_config
from fest.constants import FORMULA_NORM, HEAVY_ELEMENTS, PRECURSOR_INTENSITY
from fest.fragments.library import FragmentLibrary, effective_depth, enumerate_fragments, to_blob
from fest.fragments.matching import FragmentBatcher, explain, peak_items
from fest.models.scoring import maxsim, contrastive_loss, paired_scores

SMILES = ["CC(C)N(C(=O)C=Cc1ccc(OC)c(OC)c1)C(C)CC", "OC(=O)c1ccccc1N",
          "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "COc1cc(C=CC(=O)O)ccc1O"]


def formula_str(key, h):
    parts = [f"{e}{c}" for e, c in zip(HEAVY_ELEMENTS, key) if c]
    return "".join(parts) + (f"H{h}" if h else "")


def check_library():
    for s in SMILES:
        mf = enumerate_fragments(s, depth=2, per_formula=4)
        n = Chem.MolFromSmiles(s).GetNumAtoms()
        assert mf.n_atoms == n and len(mf.atom_set(mf.whole)) == n
        assert mf.atoms.max() < n and (mf.h_min <= mf.h_max).all()
        for key, (a, b) in mf.groups.items():
            assert np.all(np.diff(mf.cost[a:b]) >= 0), "group not sorted by cost"
            assert b - a <= 4
    bad = enumerate_fragments("[Na+].[Cl-]")
    assert bad.n_frags == 1, "multi-component should fall back to whole molecule"
    lim = [[20, 3], [30, 2]]
    assert effective_depth(15, 3, lim) == 3 and effective_depth(25, 3, lim) == 2
    assert effective_depth(31, 3, lim) == 1 and effective_depth(99, 3, []) == 3
    assert effective_depth(15, 2, lim) == 2
    # SQLite store round trip, and missing store falls back
    import sqlite3
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f.sqlite")
        lib = FragmentLibrary(depth=2, per_formula=4, db_path=path)
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("CREATE TABLE frags (smiles TEXT PRIMARY KEY, blob BLOB)")
        db.execute("INSERT INTO meta VALUES ('signature', ?)", (lib.signature(),))
        db.execute("INSERT INTO frags VALUES (?, ?)",
                   (SMILES[0], to_blob(enumerate_fragments(SMILES[0], **lib.kw))))
        db.commit(); db.close()
        a = lib.get(SMILES[0]); b = enumerate_fragments(SMILES[0], **lib.kw)
        assert lib.n_enumerated == 0 and np.array_equal(a.atoms, b.atoms) and a.groups == b.groups
        lib.get(SMILES[1]); assert lib.n_enumerated == 1   # not in store
        other = FragmentLibrary(depth=3, per_formula=4, db_path=path)
        try:
            other.get(SMILES[2]); raise AssertionError("signature mismatch not caught")
        except ValueError:
            pass
        missing = FragmentLibrary(depth=2, db_path=os.path.join(tmp, "nope.sqlite"))
        assert missing.get(SMILES[0]) is not None
    print("library ok (depth caps, store round trip, signature check)")


def synth_spectra(lib, rng):
    """Peaks from each molecule's own fragments + junk."""
    specs = []
    for s in SMILES:
        mf = lib.get(s)
        picks = rng.choice(mf.n_frags, size=min(6, mf.n_frags), replace=False)
        rows = []
        for r in picks:
            key = np.frombuffer(mf.keys[mf.gid[r]], dtype=np.uint8)
            h = int(rng.integers(mf.h_min[r], mf.h_max[r] + 1))
            rows.append([h] + key.tolist() + [float(rng.random())])
        rows.append([3, 40] + [0] * 12 + [0.5])  # unexplainable
        wk = np.frombuffer(mf.keys[mf.gid[mf.whole]], dtype=np.uint8)
        rows.append([int(mf.h_nat[mf.whole])] + wk.tolist() + [PRECURSOR_INTENSITY])
        x = torch.tensor(rows, dtype=torch.float32)
        x[:, :14] /= torch.tensor(FORMULA_NORM)
        specs.append(x)
    return specs


def check_matching(p):
    rng = np.random.default_rng(0)
    lib = FragmentLibrary.from_params(p)
    specs = synth_spectra(lib, rng)
    spec = torch.nn.utils.rnn.pad_sequence(specs, batch_first=True, padding_value=-5)
    n_peaks = [len(x) for x in specs]
    peaks, err = peak_items(spec, n_peaks)
    assert err < 1e-4
    # brute force top-k per peak
    for j, s in enumerate(SMILES):
        mf = lib.get(s)
        for i in range(len(SMILES)):
            items = {}
            for key, h, pk, _ in peaks[i]:
                items.setdefault(key, []).append((i, pk, h))
            _, _, hits = explain(mf, items, topk=p["frag_topk"])
            got = {(pk, r) for r, _, pk, _ in hits}
            ref = set()
            for key, h, pk, _ in peaks[i]:
                if key not in mf.groups:
                    continue
                a, b = mf.groups[key]
                ok = [r for r in range(a, b) if mf.h_min[r] <= h <= mf.h_max[r]]
                ok = sorted(ok, key=lambda r: mf.cost[r])[: p["frag_topk"]]
                ref |= {(pk, r) for r in ok}
            assert got == ref, (i, j)
    n_nodes = [Chem.MolFromSmiles(s).GetNumAtoms() for s in SMILES]
    bt = FragmentBatcher(lib, p)
    out = bt(SMILES, n_nodes, spec, n_peaks, train=True, stage="t")
    F_, B = out["frag_mol"].numel(), len(SMILES)
    assert out["frag_allowed"].shape == (B, F_)
    assert out["frag_feats"].shape[0] == F_
    whole = out["frag_is_whole"]
    assert whole.sum() == B and out["frag_allowed"][:, whole].all()
    # each own peak from a real fragment must be explained
    own = out["frag_pos"]
    for j in range(B):
        fs = (out["frag_mol"] == j).nonzero().flatten()
        explained = {int(pk) for f, pk, _ in own.T.tolist() if f in fs.tolist()}
        assert len(explained) >= 6, (j, explained)
    out_t = bt(SMILES, n_nodes, spec, n_peaks, train=False, stage="t2")
    # test mode: every kept row usable by its own spectrum
    for f in range(out_t["frag_mol"].numel()):
        assert out_t["frag_allowed"][out_t["frag_mol"][f], f]
    # spectrum-blind ablation: rows ignore the spectra
    pn = dict(p, frag_selection="none", frag_max_rows=10)
    bn = FragmentBatcher(lib, pn)
    o1 = bn(SMILES, n_nodes, spec, n_peaks, train=True, stage="n1")
    o2 = bn(SMILES, n_nodes, spec.flip(0), n_peaks[::-1], train=True, stage="n2")
    assert torch.equal(o1["frag_node_idx"], o2["frag_node_idx"]) and o1["frag_allowed"].all()
    print("matching ok (top-k equals brute force; 'none' is spectrum-blind)")
    return out, spec, n_peaks


def check_scoring():
    # FLARE reference loss
    src = open(os.path.join(os.path.dirname(__file__), "flare_reference_loss.py")).read()
    ns = {}
    exec(src, ns)
    B, P, R, D = 5, 7, 9, 16
    a, b = torch.randn(B, P, D), torch.randn(B, R, D)
    pm = torch.rand(B, P) > .2; pm[:, 0] = True
    rm = torch.rand(B, R) > .3; rm[:, 0] = True
    ref = ns["filip_loss_with_mask"](a, b, pm, rm, 0.05)
    s_p, s_r = maxsim(a, pm, b, rm[None].expand(B, -1, -1))
    ours = contrastive_loss(s_p, s_r, 0.05)
    assert torch.allclose(ref, ours, atol=1e-5), (ref, ours)
    diag = paired_scores(a, pm, b, rm)
    assert torch.allclose(diag, 0.5 * (s_p + s_r).diagonal(), atol=1e-5)
    print(f"scoring ok (equals FLARE loss: {ref.item():.5f})")


def make_dataset(tmp, p):
    """Tiny MassSpecGym-like tsv + MIST JSONs + candidates."""
    lib = FragmentLibrary.from_params(p)
    rng = np.random.default_rng(1)
    rows, cands = [], {}
    sub = os.path.join(tmp, "sub")
    os.makedirs(sub)
    folds = ["train", "train", "val", "test"]
    k = 0
    for rep in range(3):
        for s, fold in zip(SMILES, folds):
            mf = lib.get(s)
            ident = f"S{k}"; k += 1
            forms, mzs = [], []
            for r in rng.choice(mf.n_frags, size=min(5, mf.n_frags), replace=False):
                key = np.frombuffer(mf.keys[mf.gid[r]], dtype=np.uint8)
                forms.append(formula_str(key, int(mf.h_nat[r]))); mzs.append(float(50 + 10 * len(forms)))
            json.dump({"output_tbl": {"mz": mzs, "formula": forms,
                                      "ms2_inten": rng.random(len(forms)).tolist()}},
                      open(os.path.join(sub, ident + ".json"), "w"))
            wk = np.frombuffer(mf.keys[mf.gid[mf.whole]], dtype=np.uint8)
            rows.append(dict(identifier=ident, smiles=s, fold=fold, precursor_mz=300.0,
                             formula=formula_str(wk, int(mf.h_nat[mf.whole]))))
    cands[SMILES[3]] = SMILES[::-1] + ["CCO.CC"]
    cands[SMILES[2]] = list(SMILES)  # val target, for test_fold=val
    tsv = os.path.join(tmp, "msg.tsv")
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    cj = os.path.join(tmp, "cands.json")
    json.dump(cands, open(cj, "w"))
    return tsv, sub, cj


def check_end_to_end(base_overrides):
    import pytorch_lightning as pl
    from fest.data.datasets import TestDataModule, TrainDataModule
    from fest.models.fest import FEST

    with tempfile.TemporaryDirectory() as tmp:
        p0 = load_config(None, base_overrides)
        tsv, sub, cj = make_dataset(tmp, p0)
        over = base_overrides + [
            f"dataset_pth={tsv}", f"subformula_dir={sub}", f"candidates_pth={cj}",
            f"experiment_root={tmp}/exp", "batch_size=4", "test_batch_size=3",
            "num_workers=0", "accelerator=cpu", "max_epochs=2", "log_every_n_steps=1",
            "embed_dim=32", "peak_dims=[32,32]", "gnn_channels=[16,32]", "frag_feat_dim=8",
            "peak_ff_dim=32", "peak_attn_heads=2", f"atom_in_dim={4 if not REAL_DGL else 'null'}"]
        p = load_config(None, over)
        torch.manual_seed(0)
        model = FEST(**p)
        bt = FragmentBatcher(FragmentLibrary.from_params(p), p)
        dm = TrainDataModule(p, bt)
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        loss = model.step(batch, "train")
        loss.backward()
        for name, mod in [("peak", model.peak_enc), ("gcn", model.gcn), ("frag", model.frag_enc)]:
            g = sum(x.grad.abs().sum().item() for x in mod.parameters() if x.grad is not None)
            assert g > 0, f"no gradient into {name}"
        trainer = pl.Trainer(accelerator="cpu", max_epochs=2, logger=False,
                             enable_checkpointing=False, enable_progress_bar=False)
        trainer.fit(model, datamodule=dm)
        p["result_pth"] = os.path.join(tmp, "res.pkl")
        model.hparams["result_pth"] = p["result_pth"]
        tdm = TestDataModule(p, FragmentBatcher(FragmentLibrary.from_params(p), p))
        trainer.test(model, datamodule=tdm)
        res = pd.read_pickle(p["result_pth"])
        assert len(res) == 3 and (res["rank"] >= 1).all()
        assert all(len(c) == 4 for c in res["candidates"])
    print(f"end-to-end ok ({base_overrides})")



def pair_rows(out, j, i, off):
    """Atom sets of the rows spectrum i may use for molecule j."""
    seg, idx, fmol, allowed = out["frag_seg"], out["frag_node_idx"], out["frag_mol"], out["frag_allowed"]
    return {frozenset((idx[seg == f] - off[j]).tolist())
            for f in (fmol == j).nonzero().flatten().tolist() if allowed[i, f]}


def check_train_equals_test():
    """Pairwise training rows of (spectrum i, molecule j) == test rows."""
    rng = np.random.default_rng(3)
    base = load_config(None, ["frag_depth=2", "frag_topk=2"])
    lib = FragmentLibrary.from_params(base)
    specs = []
    for s in SMILES:  # dense pseudo-spectra so molecules cross-select
        mf = lib.get(s)
        rows = []
        for r in rng.choice(mf.n_frags, size=min(25, mf.n_frags), replace=False):
            key = np.frombuffer(mf.keys[mf.gid[r]], dtype=np.uint8)
            rows.append([int(mf.h_nat[r])] + key.tolist() + [float(rng.random())])
        x = torch.tensor(rows, dtype=torch.float32)
        x[:, :14] /= torch.tensor(FORMULA_NORM)
        specs.append(x)
    spec = torch.nn.utils.rnn.pad_sequence(specs, batch_first=True, padding_value=-5)
    n_peaks = [len(x) for x in specs]
    n_nodes = [Chem.MolFromSmiles(s).GetNumAtoms() for s in SMILES]
    off = np.cumsum([0] + n_nodes)
    B, cross = len(SMILES), 0
    for sel, cap, whole in [("magma", 0, True), ("magma", 4, True), ("magma", 128, True),
                            ("magma", 3, False), ("none", 10, True)]:
        p = dict(base, frag_selection=sel, frag_max_rows=cap, frag_keep_whole=whole)
        bt = FragmentBatcher(lib, p)
        out = bt(SMILES, n_nodes, spec, n_peaks, train=True, stage="eq")
        f = out["frag_pos"][0]
        assert out["frag_allowed"][out["frag_mol"][f], f].all(), "aux positive outside own rows"
        for i in range(B):
            for j in range(B):
                o = bt([SMILES[j]], [n_nodes[j]], spec[i:i + 1, : n_peaks[i]], [n_peaks[i]],
                       train=False, stage="eq_test")
                test = pair_rows(o, 0, 0, [0])
                assert pair_rows(out, j, i, off) == test, (sel, cap, whole, i, j)
                if cap:
                    assert len(test) <= cap
                if sel == "magma" and i != j:
                    cross += any(len(r) < n_nodes[j] for r in test)
    assert cross > 0
    print(f"train masks equal test masks ({cross} negative pairs with selected fragments)")


def load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"fest_script_{name}", os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # lets Pool pickle its functions
    spec.loader.exec_module(mod)
    return mod


def run_script(mod, argv):
    old, sys.argv = sys.argv, argv
    try:
        mod.main()
    finally:
        sys.argv = old


def check_scripts():
    """scripts/train.py (val_contr_loss checkpoint, --resume) and scripts/test.py."""
    import glob
    import yaml

    train_mod, test_mod = load_script("train"), load_script("test")
    base = ["frag_depth=2", "frag_topk=2"]
    with tempfile.TemporaryDirectory() as tmp:
        tsv, sub, cj = make_dataset(tmp, load_config(None, base))
        cfg = dict(frag_depth=2, frag_topk=2, dataset_pth=tsv, subformula_dir=sub, candidates_pth=cj,
                   experiment_root=f"{tmp}/exp", batch_size=4, test_batch_size=3, num_workers=0,
                   accelerator="cpu", log_every_n_steps=1, embed_dim=32, peak_dims=[32, 32],
                   gnn_channels=[16, 32], frag_feat_dim=8, peak_ff_dim=32, peak_attn_heads=2,
                   atom_in_dim=None if REAL_DGL else 4)
        path = os.path.join(tmp, "cfg.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f)
        exp = os.path.join(tmp, "exp", "fest")
        epoch = lambda: torch.load(os.path.join(exp, "last.ckpt"), map_location="cpu",
                                   weights_only=False)["epoch"]
        run_script(train_mod, ["train.py", "--config", path, "--set", "max_epochs=1"])
        e1 = epoch()
        assert glob.glob(os.path.join(exp, "best-*val_contr_loss=*.ckpt")), os.listdir(exp)
        run_script(train_mod, ["train.py", "--config", path, "--set", "max_epochs=2", "--resume"])
        assert epoch() > e1 and os.path.isdir(os.path.join(exp, "logs_resume1"))
        assert os.path.isfile(os.path.join(exp, "logs", "metrics.csv")), "first metrics.csv lost"
        run_script(test_mod, ["test.py", "--config", os.path.join(exp, "config.yaml"), "--ckpt", "best",
                       "--set", "frag_cache_size=5000", "graph_cache_size=20000"])
        res = pd.read_pickle(os.path.join(exp, "result_best_cand_by_mass.pkl"))
        assert len(res) == 3 and (res["rank"] >= 1).all()
        run_script(test_mod, ["test.py", "--config", os.path.join(exp, "config.yaml"), "--ckpt", "best",
                              "--set", "test_fold=val", "test_name=val_by_mass"])
        val = pd.read_pickle(os.path.join(exp, "result_best_val_by_mass.pkl"))
        assert len(val) == 3 and (val["rank"] >= 1).all() and all(len(c) == 4 for c in val["candidates"])
        assert set(val["identifier"]).isdisjoint(res["identifier"])
        pre = load_script("precompute_fragments")
        pv = load_config(path, ["test_fold=val"])
        assert pre.collect(pv, "test") == sorted(SMILES)
        assert pre.collect(load_config(path), "test") == sorted(SMILES)
    print("scripts ok (train, val_contr_loss checkpoint, --resume, test, test_fold=val)")


def check_ranked_targets():
    from fest.data.datasets import ranked_targets

    df = pd.DataFrame(dict(smiles=[f"C{'C' * i}O" for i in range(10)] * 2,
                           fold=["val"] * 10 + ["test"] * 10))
    p = load_config(None, ["test_fold=val", "test_sample_mols=4"])
    a, b = ranked_targets(p, df), ranked_targets(p, df.sample(frac=1, random_state=3))
    assert a == b and len(a) == 4, "sample must not depend on row order"
    assert ranked_targets(load_config(None, ["test_fold=val"]), df) == set(df.smiles)
    print("ranked targets ok (deterministic sample)")


def check_count_baseline():
    """scripts/count_baseline.py vs brute force with explain(), then evaluate.py."""
    import multiprocessing

    from fest.data.spectra import spectrum_peaks

    cb, ev = load_script("count_baseline"), load_script("evaluate")
    keys = (np.array([-3, -3, -2, -3]), np.array([1.0, 0.5, 0.0, 1.0]))
    assert cb.tie_stats(keys[:1], [False, True, False, False]) == (0, 3)
    assert cb.tie_stats(keys, [False, False, False, True]) == (1, 2)
    s = cb.ordered_scores(keys, 0, "x")
    assert sorted(s) == [1, 2, 3, 4] and s[1] == 4 and s[2] == 1
    base = ["frag_depth=2", "frag_topk=2"]
    with tempfile.TemporaryDirectory() as tmp:
        tsv, sub, cj = make_dataset(tmp, load_config(None, base))
        over = base + [f"dataset_pth={tsv}", f"subformula_dir={sub}", f"candidates_pth={cj}"]
        out = os.path.join(tmp, "cb")
        cfg = os.path.join(REPO, "configs", "defaults.yaml")
        run_script(cb, ["count_baseline.py", "--config", cfg, "--set", *over, "--out_dir", out,
                        "--workers", "1"])
        p = load_config(None, over)
        lib = FragmentLibrary.from_params(p)
        res = pd.read_pickle(os.path.join(out, "result_count_cand_by_mass.pkl"))
        resc = pd.read_pickle(os.path.join(out, "result_count_cost_cand_by_mass.pkl"))
        tbl = pd.read_csv(tsv, sep="\t").set_index("identifier")
        assert len(res) == len(resc) == 3 and (res["rank"] >= 1).all() and (resc["rank"] >= 1).all()
        for row in res.itertuples():
            assert len(row.candidates) == 4
            meta = tbl.loc[row.identifier]
            x = spectrum_peaks(row.identifier, meta["formula"], meta["precursor_mz"], p)
            items, _ = peak_items(x[None], [len(x)])
            by_key = {}
            for key, h, pk, _ in items[0]:
                by_key.setdefault(key, []).append((0, pk, h))
            for c, n, cost in zip(row.candidates, row.n_explained, row.cost):
                _, _, hits = explain(lib.get(c), by_key, topk=0)
                best = {}
                for f, _, pk, _ in hits:
                    best[pk] = min(best.get(pk, np.inf), float(lib.get(c).cost[f]))
                assert n == len(best), (c, n, len(best))
                assert abs(cost - sum(best.values())) < 1e-4
            tgt = row.labels.index(True)
            assert row.n_explained[tgt] == len(items[0]) == max(row.n_explained)
        if multiprocessing.get_start_method() == "fork":
            run_script(cb, ["count_baseline.py", "--config", cfg, "--set", *over, "--out_dir",
                            out + "_pool", "--workers", "2"])
            for v in ("count", "count_cost"):
                a, b = (pd.read_pickle(os.path.join(d, f"result_{v}_cand_by_mass.pkl"))
                        for d in (out, out + "_pool"))
                assert a.equals(b), f"{v}: pool result differs"
        run_script(ev, ["evaluate.py", os.path.join(out, "result_count_cand_by_mass.pkl"),
                        "--ci", "--n_resamples", "200"])
        assert os.path.isfile(os.path.join(out, "result_count_cand_by_mass_rank_at_k.txt"))
        assert "expected over tie orders" in open(os.path.join(out, "summary_cand_by_mass.txt")).read()
    print("count baseline ok (brute-force match, ties, evaluate.py)")


if __name__ == "__main__":
    p = load_config(None, ["frag_depth=2", "frag_topk=2"])
    check_library()
    check_matching(p)
    check_train_equals_test()
    check_scoring()
    check_ranked_targets()
    for extra in ([], ["aux_weight=0.0"], ["frag_selection=none", "frag_max_rows=12"],
                  ["frag_encoder=context", "frag_pool=max", "frag_features=[]"],
                  ["peak_weighting=intensity", "aux_positive=best", "aux_candidates=own_selected",
                   "aux_temp=0.1", "aux_use_precursor=false", "frag_pool=sum", "grad_clip=1.0",
                   "frag_keep_whole=false", "frag_h_penalty=0.5"]):
        check_end_to_end(["frag_depth=2", "frag_topk=2"] + extra)
    check_scripts()
    check_count_baseline()
    print(f"ALL TESTS PASSED (real DGL: {REAL_DGL})")
