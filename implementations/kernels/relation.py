"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch



# source/foundation/sprint11/model.py:6
def at(a, j):
    return a[t.arange(len(a)), :, j]

# source/foundation/sprint11/model.py:10
def features(y, m, b, j, ids=None):
    # ids are roster slot metadata; no actual assignment labels
    if ids is None:
        ids = t.arange(11)
    role = ids[j]
    N = len(y)
    q = at(b, j)
    miss = at(m, j)
    vel = t.diff(b, dim=1, prepend=b[:, :1]) * 5
    center = y.sum(2) / (~m).sum(2).clamp_min(1)[..., None]
    own = F.one_hot(role, 11).float()[:, None].expand(-1, 40, -1)
    clock = t.linspace(-1, 1, 40)[None, :, None].expand(N, -1, -1)
    base = t.cat([(q - 25) / 30, miss[..., None], clock], -1)
    # last observed anchor and finite difference, before current gap
    time = t.arange(40)[None, :]
    k = t.where(miss, -1, time).cummax(1).values
    two = (k >= 1) & ~miss.gather(1, (k - 1).clamp_min(0))
    v = at(vel, j).gather(1, k.clamp_min(0)[..., None].expand_as(q)) * two[..., None]
    init = t.cat([v / 18, (time - k)[..., None] / 40, (k >= 0)[..., None].float()], -1)
    delta = b - q[:, :, None]
    dist = delta.norm(dim=-1, keepdim=True)
    close = ((at(vel, j)[:, :, None] - vel) * delta).sum(-1, keepdim=True) / (dist + 1)
    team = ids[None, :] // 5 == role[:, None] // 5
    ball = (ids == 10)[None].expand(N, -1)
    groups = [team & ~ball, ~team & ~ball, ball]
    edge = t.cat([delta / 30, dist / 45, close / 20, (dist < 5).float(), vel / 18], -1)
    msgs = []
    for group in groups:
        live = group[:, None] & ~m & (ids[None, None] != role[:, None, None])
        weight = (-dist / 8).exp() * live[..., None]
        msgs.append((edge * weight).sum(2) / weight.sum(2).clamp_min(0.00001))
    # pregame same-role opponent is a heuristic proxy, not true assignment
    peer = t.where(role == 10, 0, (role + 5) % 10)
    other = at(b, ids.argsort()[peer])
    prior = t.cat([own, (other - q) / 30, (center - q) / 30, at(vel, j) / 20], -1)
    return t.cat([base, init, *msgs, prior], -1), q, miss

# source/foundation/sprint11/model.py:70
class Rel(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.code = code
        keep = t.ones(46)
        for c, start, end in [("A", 4, 8), ("B", 8, 29), ("D", 29, 46)]:
            if c not in code:
                keep[start:end] = 0
        for n, tag in enumerate(["-team", "-opp", "-ball"]):
            if tag in code:
                keep[8 + 7 * n : 15 + 7 * n] = 0
        self.register_buffer("keep", keep)
        self.enc = nn.Sequential(
            nn.Linear(46, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.joint = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 24))
        self.out = nn.Linear(24, 18)
        self.logit = nn.Linear(24, 3)

    def forward(self, a, q):
        h = self.enc(a * self.keep)
        act = h.reshape(-1, 8, 5, 24).mean(2).repeat_interleave(5, 1)
        g = h.mean(1, keepdim=True).expand_as(h)
        z = self.joint(t.cat([h, act, g], -1))
        o = self.out(z).reshape(-1, 40, 3, 6)
        mu = q[:, :, None] + o[..., :2] * 15
        scale = 0.5 + F.softplus(o[..., 2:4]) * 8
        factor = o[..., 4:] * 3
        return mu, scale, factor, self.logit(z.mean(1)), z

# source/foundation/sprint11/model.py:48
def logdensity(mu, s, u, w, target, mask):
    # independent branch score terms except shared rank-one covariance
    d = (target[:, :, None] - mu) / s
    v = u / s
    a = mask[:, :, None, None]

    def red(x):
        return (x * a).sum((1, 3))

    h = 1 + red(v.square())
    return (
        -0.5
        * (
            red(d.square())
            - red(d * v).square() / h
            + red(2 * s.log() + 1.837877)
            + h.log()
        ),
        w,
    )
