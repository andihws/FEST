"""FLARE's filip_loss_with_mask, copied verbatim for an equivalence test."""
import torch
import torch.nn.functional as F


def _safe_divide(num, denom, eps=1e-8):
    return num / (denom + eps)


# ---------- Single-GPU masked fine-grained (FLARE) loss ----------
def filip_loss_with_mask(a_tokens, b_tokens, mask_a, mask_b, temperature=0.07):
    """
    Single-GPU fine-grained loss for modality A (spectra peaks) and modality B (graph nodes),
    accounting for padding masks.

    Args:
        a_tokens: (B, N_a, D)   float tensor (will be normalized to unit vectors)
        b_tokens: (B, N_b, D)
        mask_a:   (B, N_a)      bool or byte tensor (True=valid)
        mask_b:   (B, N_b)      bool or byte tensor
        temperature: scalar or 0-dim tensor (learnable ok)

    Returns:
        scalar loss
    """
    device = a_tokens.device
    B, N_a, D = a_tokens.shape
    N_b = b_tokens.shape[1]

    # normalize to cos sim
    a = F.normalize(a_tokens, dim=-1)
    b = F.normalize(b_tokens, dim=-1)

    # Expand to compute all pairwise (batch-wise) similarities:
    # sim shape: (B, B, N_a, N_b)  where sim[i,j,k,l] = dot(a[i,k], b[j,l])
    a_exp = a.unsqueeze(1).expand(-1, B, -1, -1)  # (B, B, N_a, D)
    b_exp = b.unsqueeze(0).expand(B, -1, -1, -1)  # (B, B, N_b, D)
    sim = torch.einsum('bijd,bitd->bijt', a_exp, b_exp)  # (B, B, N_a, N_b)

    # Expand masks to (B, B, N_a) and (B, B, N_b)
    mask_a_exp = mask_a.unsqueeze(1).expand(-1, B, -1)  # (B, B, N_a)
    mask_b_exp = mask_b.unsqueeze(0).expand(B, -1, -1)  # (B, B, N_b)

    # ---- A -> B similarity (s_a2b) ----
    # For every a-token we need max over valid b-tokens.
    # Set invalid positions in sim to -inf before max.
    sim_a2b = sim.clone()
    invalid_b = ~mask_b_exp.unsqueeze(2).expand(-1, -1, sim_a2b.size(2), -1)  # (B, B, N_a, N_b)
    sim_a2b[invalid_b] = float('-inf')

    # max over b tokens -> (B, B, N_a)
    max_over_b = sim_a2b.max(dim=3).values

    # zero-out padded a-tokens then average over valid tokens
    max_over_b = max_over_b * mask_a_exp  # padded a tokens get zero
    denom_a = mask_a_exp.sum(dim=2).clamp(min=1).to(sim.dtype)  # (B, B)
    s_a2b = max_over_b.sum(dim=2) / denom_a  # (B, B)

    # ---- B -> A similarity (s_b2a) ----
    sim_b2a = sim.clone()
    invalid_a = ~mask_a_exp.unsqueeze(3).expand(-1,-1,-1,sim_b2a.size(3))  # (B, B, N_a, N_b)
    sim_b2a[invalid_a] = float('-inf')

    max_over_a = sim_b2a.max(dim=2).values  # (B, B, N_b)
    max_over_a = max_over_a * mask_b_exp
    denom_b = mask_b_exp.sum(dim=2).clamp(min=1).to(sim.dtype)
    s_b2a = max_over_a.sum(dim=2) / denom_b  # (B, B)

    # logits and loss
    logits_a2b = s_a2b / temperature
    logits_b2a = s_b2a / temperature

    labels = torch.arange(B, device=device, dtype=torch.long)
    loss_a2b = F.cross_entropy(logits_a2b, labels)
    loss_b2a = F.cross_entropy(logits_b2a, labels)

    return 0.5 * (loss_a2b + loss_b2a)
