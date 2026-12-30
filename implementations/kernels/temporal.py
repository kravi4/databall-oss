"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch

import itertools

# source/foundation/sprint12/assignment.py:4
def velocity(y):
    return t.diff(y, dim=1, prepend=y[:, :1]) * 5

# source/foundation/sprint12/follow.py:6
def design(x, j):
    # always erase target before all computations
    r = t.arange(len(x))
    y = x.clone()
    y[r, :, j] = 0
    attack = (y[:, :30, :10, 0].sum((1, 2)) / (30 * 9) > 47).float() * 2 - 1
    sign = t.stack([attack, t.ones_like(attack)], 1)[:, None, None]
    z = (y - t.tensor([47, 25])) * sign
    side = (j < 5)[:, None, None, None]
    opp = t.where(side, z[:, :, 5:10], z[:, :, :5])
    own = t.where(side, z[:, :, :5], z[:, :, 5:10])
    own = own[(t.arange(5) != j[:, None, None] % 5).expand(-1, 40, -1)].reshape(
        len(y), 40, 4, 2
    )
    vel = velocity(opp)
    dist = t.cdist(opp, own)
    srt = dist.sort(-1)
    closest = own.gather(2, srt.indices[:, :, :, :1].expand_as(opp))
    second = t.cdist(opp, opp).sort(-1).values[..., 1:3]
    ball = z[:, :, 10:]
    time = t.linspace(-1, 1, 40)[None, :, None, None].expand(len(x), 40, 5, 1)
    f = t.cat(
        [
            opp / 35,
            vel / 16,
            (opp - closest) / 12,
            srt.values / 20,
            second / 15,
            (ball - opp) / 22,
            (own.mean(2, keepdim=True) - opp) / 22,
            (opp - opp[:, :1]) / 30,
            time,
            side.float().expand_as(time),
        ],
        -1,
    )
    return f, opp, sign[:, 0, 0]

# source/foundation/sprint12/follow.py:45
class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(20, 24)
        self.blocks = nn.ModuleList(
            [nn.Conv1d(24, 24, 3, padding=i, dilation=i) for i in (1, 2, 4, 8)]
        )
        self.out = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, f, opp, sg):
        n = len(f)
        z = self.inp(f).transpose(1, 2).reshape(-1, 40, 24).transpose(1, 2)
        for conv in self.blocks:
            z = z + F.silu(conv(z))
        z = z.transpose(1, 2).reshape(n, 5, 40, 24).transpose(1, 2)
        o = self.out(
            t.cat(
                [
                    z,
                    z.mean(1, keepdim=True).expand_as(z),
                    z.mean(2, keepdim=True).expand_as(z),
                ],
                3,
            )
        )
        p = ((opp + o[:, :, :, :2] * 5) * o[:, :, :, 2:].softmax(2)).sum(2)
        return p * sg[:, None] + t.tensor([47, 25])

# source/foundation/sprint13/model13.py:32
def ridge(a, b, pen=40):
    a = a.flatten(0, 1)
    b = b.flatten(0, 1)
    return t.linalg.solve(a.T @ a + pen * t.eye(a.shape[-1]), a.T @ b)

# source/foundation/sprint13/model13.py:38
def shift(a, k):
    return a[:, (t.arange(40) + k).clip(0, 39)]

# source/foundation/sprint13/paths.py:4
center = t.tensor([47.0, 25.0])

# source/foundation/sprint13/paths.py:5
home = t.tensor([[57.0, 25], [68, 6], [68, 44], [80, 12], [72, 31]])

# source/foundation/sprint13/paths.py:6
perms = t.tensor(list(itertools.permutations(range(5))))

# source/foundation/sprint13/paths.py:9
def canonical(y, missing):
    # Both reflections and all within-side assignments, from observations at frame zero.
    n = len(y)
    r = t.arange(n)
    ball = y[:, 0, 10, 0] - 47
    trans = ball.abs() > 15
    sx = ball.sign() * t.where(trans, -1, 1)
    orig = (y[:, 0, 10, 0] - 47) * sx + 47
    prior = home[None].repeat(n, 1, 1)
    prior[:, :, 0] += t.where(trans, orig - 57, 0)[:, None]
    model = t.cat([prior, prior.clone()], 1)
    model[:, 5:, 0] += 4 + 6.4 * trans[:, None]

    def align(sy):
        sg = t.stack([sx, t.full_like(sx, sy)], 1)
        a = (y[:, 0, :10] - center) * sg[:, None] + center
        maps = []
        cost = 0
        for k in [0, 5]:
            d = (model[:, k : k + 5, None] - a[:, None, k : k + 5]).square().sum(3)
            d = d.masked_fill(missing[:, None, k : k + 5], 0)
            mat = sum(d[:, i, perms[:, i]] for i in range(5))
            c, m = mat.min(1)
            cost = cost + c
            maps.append(perms[m] + k)
        return cost, sg, t.cat(maps, 1)

    a, b = align(1), align(-1)
    sg, order = [t.where((a[0] < b[0])[:, None], u, v) for u, v in zip(a[1:], b[1:])]
    order = t.cat([order, t.full((n, 1), 10)], 1)
    z = (y - center) * sg[:, None, None] + center
    return z.gather(2, order[:, None, :, None].expand_as(y)), order, sg

# source/foundation/sprint14/expert.py:5
def encode(y, j):
    r = t.arange(len(y))
    hidden = t.arange(11) == j[:, None]
    z, order, sg = canonical(y.masked_fill(hidden[:, None, :, None], 0), hidden)
    ix = order.argsort()[r, j]
    z = (z - center).masked_fill((j[:, None] == order)[:, None, :, None], 0)
    side = (j >= 5)[:, None, None, None]
    opp = t.where(side, z[:, :, :5], z[:, :, 5:10])
    paired = z[r, :, (ix + 5) % 10]
    ball = z[:, :, 10]
    # Initial estimate from opponent translated towards missing player's team
    guess = paired[:, 0].clone()
    guess[:, 0] += t.where(j >= 5, 1, -1) * t.where(ball[:, 0, 0].abs() > 15, 10.4, 4.0)
    prior = guess[:, None].expand(-1, 40, -1)
    rel = F.one_hot(ix, 10).float()[:, None].expand(-1, 40, -1)
    time = t.linspace(-1, 1, 40)[None, :, None].expand(len(y), -1, -1)
    d = z.diff(dim=1, prepend=z[:, :1])
    f = t.cat(
        [
            z.flatten(2) / 32,
            d.flatten(2).clamp(-4, 4) / 4,
            paired / 25,
            prior / 25,
            rel,
            time,
        ],
        2,
    )
    return f, t.cat([opp, ball[:, :, None], prior[:, :, None]], 2), sg

# source/foundation/sprint14/expert.py:36
class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(59, 64)
        self.layers = nn.ModuleList([nn.Linear(64 * 3, 64) for k in range(4)])
        self.read = nn.Linear(64, 9)

    def forward(self, f, pts, g):
        h = F.silu(self.emb(f))
        for k, op in zip((1, 2, 4, 8), self.layers):
            h = h + F.silu(op(t.cat([shift(h, -k), h, shift(h, k)], 2)))
        a = self.read(h)
        return (
            (a[:, :, :7].softmax(-1)[:, :, :, None] * pts).sum(2) + a[:, :, 7:] * 5
        ) * g[:, None] + center

# source/foundation/sprint15/train15.py:84
class Net(Temporal):
    def __init__(self, s):
        super().__init__()
        self.domain = nn.Linear(24, 2)
        self.mem = nn.Sequential(
            nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 24, bias=False)
        )
        nn.init.zeros_(self.mem[-1].weight)

    def forward(self, f, o, sg, c=None):
        z = self.inp(f)
        if c is not None:
            z = z + (self.mem(c) - self.mem(t.zeros_like(c)))[:, None]
        z = z.transpose(1, 2).reshape(-1, 40, 24).transpose(1, 2)
        for block in self.blocks:
            z = z + F.silu(block(z))
        z = z.transpose(1, 2).reshape(len(f), 5, 40, 24).transpose(1, 2)
        a = self.out(
            t.cat([z, z.mean(1, True).expand_as(z), z.mean(2, True).expand_as(z)], 3)
        )
        pred = ((o + 5 * a[:, :, :, :2]) * a[:, :, :, 2:].softmax(2)).sum(2) * sg[
            :, None
        ] + center
        return pred, z.mean((1, 2))

# source/foundation/sprint16/learn16.py:44
class Intent(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.net = Net(s)
        self.proj = nn.Sequential(nn.Linear(24, 16), nn.SiLU())
        self.act = nn.Linear(16, 5)
        self.goal = nn.Linear(21, 2)

    def forward(self, d, c=None):
        p, u = self.net(*d, c)
        z = self.proj(u)
        a = self.act(z)
        dest = p[:, -1] + self.goal(t.cat([z, a.softmax(1)], 1)) * 4
        return p, z, a, dest
