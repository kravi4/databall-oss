"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

OUT=None
import pandas as pd
from replay_stats import require

# source/veteran/skills_v4/state.py:11
BOX = "score passing boards steals blocks losses longrange".split()

# source/veteran/skills_v4/state.py:12
CREDIT = ["creation", "finish", "defense", "inside"]

# source/veteran/skills_v4/state.py:13
DIM = BOX + CREDIT

# source/veteran/skills_v5/data.py:37
SKILLS = DIM + ["emb_pca", "decayed", "age_prior", "uncertainty", "injury"]

# source/veteran/skills_v5/model.py:10
INDEX = ["i" + str(i) for i in range(10)]

# source/veteran/skills_v5/model.py:13
CHANNELS = [
    "spacing",
    "dependency",
    "conversion",
    "competition",
    "compensation",
    "protection",
    "rebounding",
    "transition",
    "redundancy",
    "scarcity",
]

# source/veteran/skills_v5/model.py:27
def pair(x):
    # Mean over distinct ordered pairs. Signals are standardized proxies.
    (
        scoring,
        passing,
        boards,
        steals,
        blocks,
        loss,
        shooting,
        creation,
        finish,
        defense,
        inside,
    ) = x[..., :11].unbind(-1)

    def cross(a, b):
        return (a.sum(1) * b.sum(1) - (a * b).sum(1)) / 20

    return torch.stack(
        [
            cross(shooting, inside),
            cross(passing, -creation),
            cross(passing, finish),
            cross(scoring, creation),
            cross(defense, (-defense).relu()),
            cross(blocks, steals),
            cross(boards, boards),
            cross(steals, inside),
            cross(shooting, shooting),
            cross(passing, (-passing).relu()),
        ],
        1,
    )

# source/veteran/skills_v5/model.py:63
class Lineup(nn.Module):
    def __init__(self):
        super().__init__()
        k = len(SKILLS)
        self.link = nn.Linear(k, 4, bias=False)
        self.pairs = nn.Linear(14, 2)
        self.roles = nn.Linear(k, 5)
        self.limits = nn.Linear(17, 2)
        self.encode = nn.Sequential(
            nn.Linear(k, 16), nn.Tanh(), nn.Linear(16, 12), nn.Tanh()
        )
        self.read = nn.Sequential(nn.Linear(12, 10), nn.Tanh(), nn.Linear(10, 2))
        self.node = nn.Linear(k, 10)
        self.edge = nn.Linear(20, 10)
        self.graph = nn.Linear(10, 2)
        self.query = nn.Linear(k, 8)
        self.key = nn.Linear(k, 8)
        self.value = nn.Linear(k, 8)
        self.attend = nn.Sequential(nn.Linear(8, 10), nn.Tanh(), nn.Linear(10, 2))

    def forward(self, x):
        u = self.link(x)
        pairs = self.pairs(
            torch.cat([pair(x), (u.sum(1).square() - u.square().sum(1)) / 20], 1)
        )
        r = x[:, :, [1, 2, 4, 6, 7, 9]]
        limits = self.limits(
            torch.cat(
                [r.amin(1), r.amax(1), self.roles(x).softmax(-1).sum(1).log1p()], 1
            )
        )
        sets = self.read(self.encode(x).mean(1))
        h = self.node(x).tanh()
        graph = self.graph(
            self.edge(torch.cat([h, (h.sum(1, keepdim=True) - h) / 4], 2))
            .tanh()
            .mean(1)
        )
        weights = (self.query(x) @ self.key(x).transpose(1, 2) / 8**0.5).softmax(-1)
        attention = self.attend((weights @ self.value(x)).mean(1))
        return torch.stack([pairs, limits, sets, graph, attention], dim=1)

# source/veteran/skills_v5/model.py:106
def table(p, cols):
    return np.vstack([np.zeros((1, len(cols))), p[cols].fillna(0).to_numpy(float)])

# source/veteran/skills_v5/model.py:110
def baseline(g, r):
    ix = g[INDEX].to_numpy()
    return 100 * np.average(g.actual, weights=g["size"]) / 100, r[ix[:, :5], 0].sum(
        1
    ) - r[ix[:, 5:], 1].sum(1) + 2.5 * (g.home.to_numpy(float) - 0.5)

# source/veteran/skills_v5/model.py:117
def features(p, center, scale):
    x = p[SKILLS].to_numpy(float)
    return torch.tensor(
        np.vstack(
            [np.zeros((1, x.shape[1])), np.nan_to_num((x - center) / scale).clip(-3, 3)]
        ),
        dtype=torch.float32,
    )

# source/veteran/skills_v5/model.py:127
def load(p, y, arm):
    d = torch.load(OUT / f"net_{y}_{arm}.pt", weights_only=True, map_location="cpu")
    model = Lineup()
    model.load_state_dict(d["weights"])
    model.eval()
    return model, features(p, np.array(d["center"]), np.array(d["scale"])), d

# source/veteran/skills_v5/model.py:135
def train(p, g, y, arm):
    torch.manual_seed(4180 + y)
    ids = g[INDEX].to_numpy()
    raw = table(p, SKILLS)[np.unique(ids[ids > 0])]
    center = raw.mean(0)
    scale = raw.std(0).clip(0.05)
    x = features(p, center, scale)
    avg, base = baseline(g, table(p, ["off", "stop"]))
    target = (g.actual.to_numpy() - avg - base) / 8
    model = Lineup()
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.08)
    rng = np.random.default_rng(4180 + y)
    prob = g["size"].to_numpy(float)
    prob /= prob.sum()
    for _ in range(80):
        i = rng.choice(len(g), size=384, p=prob)
        idx = ids[i]
        out = model(x[idx.reshape(-1, 5)])
        pred = out[::2, :, 0] - out[1::2, :, 1]
        loss = (
            pred - torch.tensor(target[i, None], dtype=torch.float32)
        ).square().mean() + 0.08 * out.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    require(torch.isfinite(loss).item(), "nonfinite")
    torch.save(
        dict(
            weights=model.state_dict(),
            center=center.tolist(),
            scale=scale.tolist(),
            average=float(avg),
            through=str(g.available_at.max()),
        ),
        OUT / f"net_{y}_{arm}.pt",
    )
    weights = model.pairs.weight.detach().numpy()
    return [[y, arm, m, *list(8 * weights[:, i])] for i, m in enumerate(CHANNELS)]
