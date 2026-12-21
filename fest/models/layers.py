"""Small shared layers and segment operations."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Linear layers with ReLU+dropout between (as FLARE)."""

    def __init__(self, in_dim, hidden_dims, dropout=0.1):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.dropout(F.relu(x))
        return x


def segment_softmax(x, seg, n):
    mx = x.new_full((n,), -1e9).scatter_reduce(0, seg, x, reduce="amax", include_self=True)
    e = (x - mx[seg]).exp()
    s = x.new_zeros(n).index_add_(0, seg, e)
    return e / s[seg].clamp(min=1e-12)


def segment_pool(x, seg, n, mode, weights=None):
    """Pool rows of x into n segments."""
    if mode == "attention":
        return x.new_zeros(n, x.shape[-1]).index_add_(0, seg, weights.unsqueeze(-1) * x)
    if mode in ("mean", "sum"):
        out = x.new_zeros(n, x.shape[-1]).index_add_(0, seg, x)
        if mode == "sum":
            return out
        cnt = x.new_zeros(n).index_add_(0, seg, torch.ones_like(seg, dtype=x.dtype))
        return out / cnt.clamp(min=1).unsqueeze(-1)
    if mode == "max":
        idx = seg.unsqueeze(-1).expand_as(x)
        return x.new_full((n, x.shape[-1]), -1e9).scatter_reduce(
            0, idx, x, reduce="amax", include_self=True)
    raise ValueError(f"frag_pool must be attention/mean/max/sum, got {mode}")


def pad_groups(x, group, B, fill=0):
    """Rows tagged by group id -> (B, M, ...) padded and (B, M) mask."""
    counts = torch.bincount(group, minlength=B)
    M = max(int(counts.max().item()) if counts.numel() else 0, 1)
    start = torch.cumsum(counts, 0) - counts
    order = torch.argsort(group, stable=True)
    g = group[order]
    pos = torch.arange(g.numel(), device=x.device) - start[g]
    out = x.new_full((B, M) + tuple(x.shape[1:]), fill)
    out = out.index_put((g, pos), x[order])
    mask = torch.zeros(B, M, dtype=torch.bool, device=x.device)
    mask[g, pos] = True
    return out, mask
