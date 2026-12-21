"""Peak encoder: one embedding per subformula peak (FLARE-style)."""
from __future__ import annotations

import torch
import torch.nn as nn

from fest.constants import ELEMENTS, PAD_VALUE
from fest.models.layers import MLP


class PeakEncoder(nn.Module):
    def __init__(self, p):
        super().__init__()
        in_dim = len(ELEMENTS) + int(p["add_intensity"])
        dims = p["peak_dims"]
        self.mlp = MLP(in_dim, dims, dropout=p["peak_dropout"])
        layer = nn.TransformerEncoderLayer(
            d_model=dims[-1], nhead=p["peak_attn_heads"], batch_first=True,
            dim_feedforward=p["peak_ff_dim"], dropout=p["peak_attn_dropout"])
        self.transformer = nn.TransformerEncoder(layer, num_layers=p["peak_layers"])

    def forward(self, spec):
        """spec (B, P, F) padded with PAD_VALUE -> (B, P, D), mask (B, P)."""
        mask = ~torch.all(spec == PAD_VALUE, dim=-1)
        h = self.transformer(self.mlp(spec), src_key_padding_mask=~mask)
        return h, mask
