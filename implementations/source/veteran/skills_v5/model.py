"""Permutation invariant offensive and defensive lineup residuals."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from .data import OUT, SKILLS, ARMS, YEARS, require

torch.set_num_threads(1)
INDEX = ["i" + str(i) for i in range(10)]
HEADS = ["pair", "constraints", "sets", "graph", "attention"]
ALL = HEADS + ["ensemble"]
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


def table(p, cols):
    return np.vstack([np.zeros((1, len(cols))), p[cols].fillna(0).to_numpy(float)])


def baseline(g, r):
    ix = g[INDEX].to_numpy()
    return 100 * np.average(g.actual, weights=g["size"]) / 100, r[ix[:, :5], 0].sum(
        1
    ) - r[ix[:, 5:], 1].sum(1) + 2.5 * (g.home.to_numpy(float) - 0.5)


def features(p, center, scale):
    x = p[SKILLS].to_numpy(float)
    return torch.tensor(
        np.vstack(
            [np.zeros((1, x.shape[1])), np.nan_to_num((x - center) / scale).clip(-3, 3)]
        ),
        dtype=torch.float32,
    )


def load(p, y, arm):
    d = torch.load(OUT / f"net_{y}_{arm}.pt", weights_only=True, map_location="cpu")
    model = Lineup()
    model.load_state_dict(d["weights"])
    model.eval()
    return model, features(p, np.array(d["center"]), np.array(d["scale"])), d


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


@torch.no_grad()
def units(model, x, indices):
    arr = []
    for start in range(0, len(indices), 4096):
        y = model(x[indices[start : start + 4096]]).numpy() * 8
        arr.append(np.concatenate([y, y.mean(axis=1, keepdims=True)], 1))
    return np.concatenate(arr)


def main():
    p = pd.read_parquet(OUT / "profiles.parquet")
    audit = []
    terms = []
    for arm in ARMS:
        bank = []
        for year in YEARS:
            if bank:
                start = pd.Timestamp(f"{year - 1}-06-01", tz="UTC")
                g = pd.concat(bank[-3:], ignore_index=True)
                g = g[(g.known >= 8) & (g.available_at < start)].reset_index(drop=True)
                terms += train(p, g, year, arm)
                audit.append(
                    [year, arm, len(g), g["size"].sum(), g.available_at.max(), start]
                )
                print(year, arm, len(g), flush=True)
            bank.append(
                pd.read_parquet(
                    OUT / f"match_{year}_{arm}.parquet",
                    columns=INDEX + ["actual", "home", "size", "known", "available_at"],
                )
            )
    pd.DataFrame(terms, columns="season arm channel offense defense".split()).to_csv(
        OUT / "channels.csv", index=False
    )
    pd.DataFrame(
        audit, columns="season arm matchups possessions through cutoff".split()
    ).to_csv(OUT / "training.csv", index=False)


if __name__ == "__main__":
    main()
