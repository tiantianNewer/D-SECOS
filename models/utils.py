"""Shared building blocks for the CLIP and RADIO adapter models."""

import math

import torch
import torch.nn as nn


class AdaptFormer(nn.Module):
    """Bottleneck adapter added in parallel with a transformer's MLP."""

    def __init__(self, in_dim, bottle_dim=10, dtype=None, device=None):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim, dtype=dtype, device=device)
        self.down_proj = nn.Linear(in_dim, bottle_dim, dtype=dtype, device=device)
        self.relu = nn.GELU()
        self.up_proj = nn.Linear(bottle_dim, in_dim, dtype=dtype, device=device)
        self.scale = nn.Parameter(torch.ones(1, dtype=dtype, device=device))

        nn.init.kaiming_normal_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        x = self.ln(x)
        x = self.down_proj(x)
        x = self.relu(x)
        x = self.up_proj(x)
        return x * self.scale
