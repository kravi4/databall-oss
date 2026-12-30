"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

def norm(x): return np.linalg.norm(x,axis=-1)

# source/foundation/sprint25/model25.py:96
def phi(x, v, defense=True):
    opp = np.roll(x, 5, axis=1).reshape(-1, 2, 5, 2)
    d = opp[:, :, None] - x.reshape(-1, 2, 5, 1, 2)
    near = d[
        np.arange(len(x))[:, None, None],
        np.arange(2)[None, :, None],
        np.arange(5),
        norm(d).argmin(3),
    ].reshape(x.shape)
    return np.concatenate(
        [
            np.ones_like(v[..., :1]),
            v,
            (x - [76, 25]) / 20,
            near.clip(-8, 8) * defense / 5,
            np.broadcast_to(np.arange(10)[None, :, None] >= 5, v[..., :1].shape),
        ],
        -1,
    )

# source/foundation/sprint26/learn.py:33
def features(z, g):
    x = z[:, :, :10]
    v = np.diff(x, axis=1, prepend=x[:, :1])
    opp = np.roll(x, 5, axis=2).reshape(len(x), 40, 2, 5, 2)
    rel = opp[:, :, :, None] - x.reshape(len(x), 40, 2, 5, 1, 2)
    ix = norm(rel).argmin(-1)
    near = np.take_along_axis(rel, ix[..., None, None], 4).squeeze(4).reshape(x.shape)
    return np.concatenate(
        [
            (x - [75, 25]) / 20,
            v / 3,
            g[:, :, :10],
            (z[:, :, 10:] - x) / 20,
            near / 8,
            np.broadcast_to(
                np.arange(10)[None, None, :, None] >= 5, x.shape[:-1] + (1,)
            ),
        ],
        -1,
    ).astype("f")

# source/foundation/sprint26/learn.py:55
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(11, 24)
        self.graph = nn.MultiheadAttention(24, 3, batch_first=True)
        self.temp = nn.Sequential(
            nn.Conv1d(24, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 24, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 5, 1),
        )

    def forward(self, x):
        b = len(x)
        q = self.enc(x).reshape(-1, 10, 24)
        q = q + self.graph(q, q, q, need_weights=False)[0]
        y = (
            self.temp(
                q.reshape(b, 40, 10, 24)
                .transpose(1, 2)
                .reshape(-1, 40, 24)
                .transpose(1, 2)
            )
            .transpose(1, 2)
            .reshape(b, 10, 40, 5)
            .transpose(1, 2)
        )
        return (
            y[..., :2] * x[..., 4:5].clip(0, 1),
            0.15 + nn.functional.softplus(y[..., 2]),
            y[..., 3:].tanh(),
        )

# source/foundation/sprint33/learn33.py:44
def network(x, w):
    mu, sd, a, b, c, d = w
    h = np.maximum(0, ((x - mu) / sd).clip(-6, 6) @ a + b)
    return h @ c + d

# source/foundation/sprint33/learn33.py:50
def prob(x, w):
    return 1 / (1 + np.exp(-network(x, w)[..., 0].clip(-20, 20)))

# source/foundation/sprint33/learn33.py:54
def fit(x, y, epochs, seed):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mu = x.mean(0)
    sd = x.std(0).clip(0.0001)
    xx = torch.from_numpy(((x - mu) / sd).clip(-6, 6).astype("f"))
    yy = torch.from_numpy(y.astype("f"))
    net = nn.Sequential(nn.Linear(xx.shape[1], 48), nn.ReLU(), nn.Linear(48, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(xx)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(xx[idx])[:, 0], yy[idx]
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    return [mu, sd, *[p.detach().numpy().T.copy() for p in net.parameters()]]
