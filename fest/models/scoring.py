"""Set-to-set MaxSim between peaks and fragment rows, and losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _aggregate(best, mask, weights=None):
    w = mask.to(best.dtype) if weights is None else weights * mask
    return (best * w).sum(-1) / w.sum(-1).clamp(min=1e-8)


def maxsim(peaks, pmask, rows, allowed, peak_weights=None, empty_score=-1.0):
    """Scores for every (spectrum i, molecule j) pair.

    peaks (B, P, D), pmask (B, P); rows (B, R, D);
    allowed (B, B, R): rows of j usable against spectrum i.
    Returns peak->row and row->peak scores, each (B, B).
    """
    a = F.normalize(peaks, dim=-1)
    b = F.normalize(rows, dim=-1)
    sim = torch.einsum("ipd,jrd->ijpr", a, b)
    neg = torch.finfo(sim.dtype).min
    # each peak: best allowed row
    p2r = sim.masked_fill(~allowed[:, :, None, :], neg).max(-1).values
    w = None if peak_weights is None else peak_weights[:, None, :]
    s_p = _aggregate(p2r, pmask[:, None, :], w)
    # each allowed row: best peak
    r2p = sim.masked_fill(~pmask[:, None, :, None], neg).max(2).values
    s_r = _aggregate(r2p, allowed)
    empty = ~allowed.any(-1) | ~pmask.any(-1)[:, None]
    return s_p.masked_fill(empty, empty_score), s_r.masked_fill(empty, empty_score)


def combine(s_p, s_r, mode):
    if mode == "both":
        return 0.5 * (s_p + s_r)
    if mode == "peak":
        return s_p
    if mode == "row":
        return s_r
    raise ValueError("score_mode must be both/peak/row")


def contrastive_loss(s_p, s_r, temperature, mode):
    """In-batch InfoNCE, spectrum -> molecule (FLARE form)."""
    labels = torch.arange(s_p.shape[0], device=s_p.device)
    ce = lambda s: F.cross_entropy(s / temperature, labels)
    if mode == "both":
        return 0.5 * (ce(s_p) + ce(s_r))
    return ce(combine(s_p, s_r, mode))


def paired_scores(peaks, pmask, rows, rmask, peak_weights=None, mode="both", empty_score=-1.0):
    """Item-wise score of spectrum i vs molecule i (test time)."""
    a = F.normalize(peaks, dim=-1)
    b = F.normalize(rows, dim=-1)
    sim = torch.einsum("ipd,ird->ipr", a, b)
    neg = torch.finfo(sim.dtype).min
    p2r = sim.masked_fill(~rmask[:, None, :], neg).max(-1).values
    s_p = _aggregate(p2r, pmask, peak_weights)
    r2p = sim.masked_fill(~pmask[:, :, None], neg).max(1).values
    s_r = _aggregate(r2p, rmask)
    empty = ~rmask.any(-1) | ~pmask.any(-1)
    s = combine(s_p, s_r, mode)
    return s.masked_fill(empty, empty_score)


def peak_fragment_loss(peaks, rows, cand_mask, pos_mask, temperature):
    """Each labelled peak -> its MAGMa fragments, vs other candidates.

    peaks (B, P, D); rows (B, R, D); cand_mask (B, R) candidate rows;
    pos_mask (B, P, R) positives. Multi-positive InfoNCE.
    """
    has = pos_mask.any(-1)
    if not has.any():
        return peaks.sum() * 0.0
    s = torch.einsum("bpd,brd->bpr", F.normalize(peaks, dim=-1), F.normalize(rows, dim=-1))
    s = s / temperature
    neg = torch.finfo(s.dtype).min
    denom = torch.logsumexp(s.masked_fill(~cand_mask[:, None, :], neg), -1)
    num = torch.logsumexp(s.masked_fill(~pos_mask, neg), -1)
    return (denom - num)[has].mean()
