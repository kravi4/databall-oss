"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch



# source/foundation/sprint23/learn23.py:203
def mlp(i, o):
    return nn.Sequential(
        nn.Linear(i, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, o)
    )

# source/foundation/sprint23/learn23.py:209
class Gen(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.enc = mlp(n + 32, 24)
        self.dec = mlp(n + 12, 32)
        self.field = mlp(n + 33, 32)

    def loss(self, c, x):
        mu, lv = self.enc(t.cat([c, x], 1)).chunk(2, 1)
        lv = lv.clamp(-6, 4)
        v = mu + t.randn_like(mu) * (lv * 0.5).exp()
        q = self.dec(t.cat([c, v], 1))
        noise = t.randn_like(x)
        u = t.rand(len(x), 1)
        pred = self.field(t.cat([c, noise * (1 - u) + u * x, u], 1))
        return (
            (q - x).square().mean()
            + 0.003 * (mu.square() + lv.exp() - 1 - lv).mean()
            + (pred - x + noise).square().mean()
        )
