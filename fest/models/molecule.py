"""Molecule side: GCN over atoms, pooled into fragment embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn

from fest.fragments.features import feature_dim
from fest.models.layers import MLP, segment_pool, segment_softmax


class AtomGCN(nn.Module):
    """dgllife GCN as in FLARE (returns per-atom embeddings)."""

    def __init__(self, p, in_dim):
        super().__init__()
        from dgllife.model import GCN

        L = len(p["gnn_channels"])
        self.gcn = GCN(in_dim, list(p["gnn_channels"]), batchnorm=[True] * L,
                       dropout=[p["gnn_dropout"]] * L)

    def forward(self, g):
        return self.gcn(g, g.ndata["h"])


def fragment_graph(g, atom_idx, frag_seg):
    """Disjoint union of fragment-induced subgraphs (one node per entry)."""
    import dgl

    dev = atom_idx.device
    src, dst = g.edges()
    n_tot = g.num_nodes()
    order = torch.argsort(src)
    src, dst = src[order], dst[order]
    deg = torch.bincount(src, minlength=n_tot)
    ptr = torch.cumsum(deg, 0) - deg
    # expand entries to their atoms' edges
    e_deg = deg[atom_idx]
    ent = torch.repeat_interleave(torch.arange(atom_idx.numel(), device=dev), e_deg)
    start = torch.cumsum(e_deg, 0) - e_deg
    pos = ptr[atom_idx][ent] + torch.arange(ent.numel(), device=dev) - start[ent]
    nbr = dst[pos]
    # keep edges inside the same fragment
    keys, perm = torch.sort(frag_seg * n_tot + atom_idx)
    want = frag_seg[ent] * n_tot + nbr
    j = torch.searchsorted(keys, want).clamp(max=keys.numel() - 1)
    ok = keys[j] == want
    fg = dgl.graph((ent[ok], perm[j[ok]]), num_nodes=atom_idx.numel())
    fg.ndata["h"] = g.ndata["h"][atom_idx]
    return fg


class FragmentEncoder(nn.Module):
    """Fragment atoms -> pooled vector (+ descriptor MLP, residual).

    frag_encoder = "subgraph": GCN rerun on each fragment alone.
    frag_encoder = "context": GCN on whole molecule, then gather.
    """

    def __init__(self, p, gcn: AtomGCN):
        super().__init__()
        self.gcn = gcn
        self.mode = p["frag_encoder"]
        if self.mode not in ("subgraph", "context"):
            raise ValueError("frag_encoder must be 'subgraph' or 'context'")
        self.pool = p["frag_pool"]
        d = p["gnn_channels"][-1]
        if self.pool == "attention":
            self.attn = nn.Sequential(nn.Linear(d, d // 4), nn.Tanh(), nn.Linear(d // 4, 1))
        self.use_feats = bool(p["frag_features"])
        if self.use_feats:
            h = p["frag_feat_dim"]
            self.feat_mlp = MLP(feature_dim(p["frag_features"]), [h, h], dropout=0.0)
            self.out = nn.Sequential(nn.Linear(d + h, d), nn.ReLU(),
                                     nn.Dropout(p["frag_dropout"]), nn.Linear(d, d))
        self.out_proj = nn.Linear(d, p["embed_dim"]) if p["embed_dim"] != d else nn.Identity()

    def atom_embeddings(self, batch):
        idx, seg = batch["frag_node_idx"], batch["frag_seg"]
        if self.mode == "subgraph":
            return self.gcn(fragment_graph(batch["graph"], idx, seg))
        return self.gcn(batch["graph"])[idx]

    def forward(self, batch):
        n = batch["frag_mol"].numel()
        x = self.atom_embeddings(batch)
        seg = batch["frag_seg"]
        w = segment_softmax(self.attn(x).squeeze(-1), seg, n) if self.pool == "attention" else None
        pooled = segment_pool(x, seg, n, self.pool, w)
        if self.use_feats:
            f = self.feat_mlp(batch["frag_feats"].to(x))
            pooled = pooled + self.out(torch.cat([pooled, f], dim=-1))
        return self.out_proj(pooled)
