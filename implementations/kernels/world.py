"""Extracted by train_extract.py. See adjacent source citations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
t=torch



# source/foundation/sprint17/fit17.py:4
def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, m))

# source/foundation/sprint17/fit17.py:48
def decode(v):
    return F.interpolate(
        v.reshape(-1, 5, 2).transpose(1, 2), size=40, mode="linear", align_corners=True
    ).transpose(1, 2)

# source/foundation/sprint17/fit17.py:54
class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(640, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU()
        )
        self.team = mlp(48, 3)
        self.act = mlp(51, 12)
        self.goal = mlp(59, 2)
        self.direct = mlp(48, 10)
        self.path = mlp(61, 10)
        self.mix = mlp(61, 48)
        self.post = mlp(71, 8)
        self.gen = mlp(65, 10)
        self.noise = mlp(72, 10)

    def forward(self, f):
        z = self.enc(f.reshape(len(f), 10, 4, 64).mean(2).flatten(1))
        g = self.team(z)
        u = t.cat([z, g.softmax(1)], 1)
        a, b, d = self.act(u).split([5, 3, 4], 1)
        w = t.cat([u, a.softmax(1), b.softmax(1)], 1)
        dest = self.goal(w)
        h = t.cat([w, dest], 1)
        return h, g, a, b, d.sigmoid() * 40, self.direct(z), self.path(h)

    def branches(self, h):
        params = self.mix(h).reshape(-1, 4, 12)
        return (
            params[:, :, :10],
            params[:, :, 10].log_softmax(1),
            0.08 + F.softplus(params[:, :, 11]),
        )

# source/foundation/sprint18/fit18.py:48
def features(y, j):
    off = (j < 5)[:, None, None, None]
    opp = t.where(off, y[:, :, 5:10], y[:, :, :5])
    same = t.where(off, y[:, :, :5], y[:, :, 5:10])
    dist = (
        t.cdist(opp, same)
        .masked_fill((j % 5)[:, None, None, None] == t.arange(5), 90)
        .min(-1)
        .values
    )
    v = opp.diff(dim=1, prepend=opp[:, :1])
    slot = (j % 5)[:, None, None] == t.arange(5)
    sign = t.where(opp[..., 0].mean(2) > 47.0, 1.0, -1.0)[:, :, None, None] * t.where(
        off, -1.0, 1.0
    )
    anchor = opp + t.cat([sign * 3, sign * 0], 3)
    f = t.cat(
        [
            (opp - t.tensor([47, 25])) / 30,
            v / 2,
            (opp - y[:, :, 10:]) / 16,
            dist[..., None] / 8,
            slot[..., None].expand_as(sign.expand(-1, -1, 5, -1)).float(),
            sign.expand(-1, -1, 5, -1),
            off.expand(-1, 40, 5, 1).float(),
        ],
        3,
    )
    return f, anchor

# source/foundation/sprint18/fit18.py:79
class React(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(10, 24, batch_first=True)
        self.head = nn.Linear(24, 4)
        self.event = nn.Linear(48, 8)

    def forward(self, f, q):
        n = len(f)
        z = (
            self.gru(f.transpose(1, 2).reshape(n * 5, 40, 10))[0]
            .reshape(n, 5, 40, 24)
            .transpose(1, 2)
        )
        a = self.head(z)
        w = (a[..., 0] + 3 * f[..., 7]).softmax(2)
        pred = ((q + a[..., 1:3] * 2) * w[..., None]).sum(2)
        evt = self.event(t.cat([z.mean(2), (z * w[..., None]).sum(2)], 2))
        return pred, evt, w, a[..., 3]

# source/foundation/sprint19/model19.py:41
def dist(z):
    return z.square().sum(-1).sqrt()

# source/foundation/sprint19/model19.py:45
def geometry(y, j):
    # canonicalize lateral and longitudinal reflections from visible points
    n = len(j)
    mask = t.arange(11) == j[:, None]
    ctr = t.tensor([47.0, 25.0])
    g = t.where(((y - ctr) * (~mask)[:, None, :, None]).sum((1, 2)) >= 0, 1.0, -1.0)
    z = (y - ctr) * g[:, None, None]
    off = (j < 5)[:, None, None, None]
    o = t.where(off, z[:, :, 5:10], z[:, :, :5])
    s = t.where(off, z[:, :, :5], z[:, :, 5:10])
    valid = (t.arange(5) != j[:, None] % 5)[:, None, None, :]
    rim = t.tensor([42.0, 0.0])

    def unit(v):
        return v / dist(v).clamp_min(0.1)[..., None]

    def vel(v):
        return v.diff(dim=1, prepend=v[:, :1])

    q = o + unit(rim - o) * t.where(off, -3.0, 3.0)
    delta = q[:, :, :, None] - s[:, :, None]
    speed = dist(vel(delta))
    cost = (dist(delta) + 1.5 * speed).masked_fill(~valid, 0)

    def sinkhorn(c):
        w = (-c / 1.35).clamp_min(-32).exp()
        for _ in range(12):
            w = w / w.sum(3, True)
            w = w / w.sum(2, True)
        return w / w.sum(3, True)

    local = sinkhorn(0.78 * cost + 0.22 * cost.mean(1, True))
    long = sinkhorn(cost.mean(1, True))
    free = lambda w: (w * (~valid)).sum(3, True)
    basic = t.cat(
        [
            o / 40,
            vel(o) / 3,
            dist(delta).masked_fill(~valid, 100).amin(3, True) / 12,
            off.expand(n, 40, 5, 1),
        ],
        3,
    )
    ball = z[:, :, 10:]
    line = unit(rim - ball)
    lane = dist((o - ball) - ((o - ball) * line).sum(-1, True) * line)
    gap = dist(o[:, :, :, None] - o[:, :, None]).sum(3) / 100
    reach = (dist(q - ball) - dist(vel(q)) * 3).relu()
    geo = t.stack([lane / 20, gap, reach / 30, dist(o - rim) / 40], 3)
    f = t.cat([basic, geo, free(local), free(long).expand(-1, 40, -1, -1)], 3)
    return f, q, g, local, cost

# source/foundation/sprint19/model19.py:98
class Graph(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.embed = nn.Sequential(nn.Linear(12, 16), nn.SiLU())
        self.att = nn.Linear(16, 36)
        self.combine = nn.Sequential(nn.Linear(28, 16), nn.SiLU(), nn.Linear(16, 3))

    def forward(self, f, q):
        f = f.clone()
        if self.arm == "noD":
            f[..., 10:] = 0
        if self.arm == "noE":
            f[..., 6:10] = 0
        h = self.embed(f)
        a, b, v = self.att(h).chunk(3, -1)
        mix = (a @ b.transpose(-2, -1) / 3.464).softmax(-1) @ v
        if self.arm == "noB":
            mix = v.mean(2, True).expand_as(v)
        logits = self.combine(t.cat([h, mix], -1))
        score = logits[..., 0] + 1.8 * f[..., 10] + 3 * f[..., 11]
        score = 0.65 * score + 0.35 * score.mean(1, True)
        w = score.softmax(2)
        p = (w[..., None] * (q + logits[..., 1:])).sum(2)
        return p, h.mean((1, 2))

# source/foundation/sprint20/learn20.py:9
def inputs(y, j):
    d = y[:, :, 5:10]
    o = y[:, :, :5]
    diff = d[:, :, :, None] - o[:, :, None]
    dd = dist(diff)
    mv = dist(diff.diff(dim=1, prepend=diff[:, :1]))
    missing = t.arange(10) == j[:, None]
    flag = missing[:, None, 5:, None] | missing[:, None, None, :5]
    db = dist(d - y[:, :, 10:])
    ob = dist(o - y[:, :, 10:])
    time = t.arange(40)
    feat = t.stack(
        [
            dd / 10,
            mv / 3,
            db[..., None].expand_as(dd) / 20,
            ob[:, :, None].expand_as(dd) / 20,
            flag.expand_as(dd).float(),
        ],
        -1,
    )
    feat[..., :4] = feat[..., :4].masked_fill(flag[..., None], 0.0)
    return feat

# source/foundation/sprint20/learn20.py:34
def bound(p):
    return t.cat(
        [p[..., :5] / (p[..., :5].sum(2, True) / 1.35).clamp_min(1), p[..., 5:]], 3
    )

# source/foundation/sprint20/learn20.py:40
class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(5, 12, batch_first=True)
        self.state = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 6))
        self.score = nn.Linear(12, 1)
        self.null = nn.Linear(12, 1)

    def forward(self, x, lag, memory=True):
        n = len(x)
        seq = x.permute(0, 2, 3, 1, 4).reshape(-1, 40, 5)
        z = (
            self.gru(seq if memory else seq.reshape(-1, 1, 5))[0]
            .reshape(n, 5, 5, 40, 12)
            .permute(0, 3, 1, 2, 4)
        )
        if memory:
            r = t.arange(40)
            a = z.mean((2, 3))
            w = (
                (a @ a.transpose(1, 2) / 3 - (r[:, None] - r).abs() / 5)
                .masked_fill(r > r[:, None] + lag, -t.inf)
                .softmax(2)
            )
            z = 0.6 * z + 0.4 * (w @ z.flatten(2)).view_as(z)
        feat = t.cat([z.mean((2, 3)), z.amax((2, 3))], 2)
        logit = self.score(z).squeeze(-1) - 2 * x[..., 0] - 1.7 * x[..., 4]
        logits = t.cat([logit, self.null(z.mean(3)) - 3], 3)
        p = logits.softmax(3)
        for _ in range(4):
            p = bound(p)
            p = p / p.sum(3, True)
        return p, self.state(feat)

# source/foundation/sprint21/identity21.py:77
class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def forward(self, f):
        return self.net(f).squeeze(3)
