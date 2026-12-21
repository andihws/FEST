"""Peak encoder: one embedding per subformula peak (FLARE-style)."""
from __future__ import annotations

import torch
import torch.nn as nn

from fest.constants import ELEMENTS, FORMULA_NORM, MONO_MASS, PAD_VALUE
from fest.models.layers import MLP

_MASS = torch.tensor([MONO_MASS[e] for e in ELEMENTS])


class PeakEncoder(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.add_mass = p["peak_mass_feature"]
        in_dim = len(ELEMENTS) + int(p["add_intensity"]) + int(self.add_mass)
        dims = p["peak_dims"]
        self.mlp = MLP(in_dim, dims, dropout=p["peak_dropout"])
        layer = nn.TransformerEncoderLayer(
            d_model=dims[-1], nhead=p["peak_attn_heads"], batch_first=True,
            dim_feedforward=p["peak_ff_dim"], dropout=p["peak_attn_dropout"])
        self.transformer = nn.TransformerEncoder(layer, num_layers=p["peak_layers"])
        self.register_buffer("norm", torch.tensor(FORMULA_NORM), persistent=False)
        self.register_buffer("mass", _MASS.clone(), persistent=False)

    def forward(self, spec):
        """spec (B, P, F) padded with PAD_VALUE -> (B, P, D), mask (B, P)."""
        mask = ~torch.all(spec == PAD_VALUE, dim=-1)
        x = spec
        if self.add_mass:
            counts = spec[..., : len(ELEMENTS)] * self.norm
            m = (counts * self.mass).sum(-1, keepdim=True) / 1000.0
            x = torch.cat([spec, m.masked_fill(~mask.unsqueeze(-1), PAD_VALUE)], dim=-1)
        h = self.transformer(self.mlp(x), src_key_padding_mask=~mask)
        return h, mask
