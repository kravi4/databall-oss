import sys, os, json, hashlib, subprocess

sys.path.insert(0, "../sprint22")
from fit22 import (
    batch,
    mask,
    take,
    score,
    blend,
    old,
    load,
    save,
    norm,
    cap,
    t,
    np,
    Path,
    O,
)
from torch import nn
import torch.nn.functional as F

Q = Path(os.environ["Q"])
seeds = [17, 27, 41]
weights = json.loads(Path("../sprint22/evidence/weights.json").read_text())


def base(y, s, b=None, h=None, lag=39, branch=True):
    return blend(
        batch(y, s, b, h, lag, branch=branch)[0], weights[str(s.shape[1])]["full"]
    )


def labels(e):
    # exposed J has no explicit recovery tag or breakdown class
    active = (e != e[:, :1]).sum(-1)
    tag = np.select(
        [(e == 5).any(2), active >= 4, active == 2, active == 1], [4, 3, 1, 2], 0
    )
    for j in range(1, 6):
        tag[:, j:] = np.where(
            (active[:, j:] == 0) & (active[:, :-j] > 0), 6, tag[:, j:]
        )
    return tag


def tensor(x):
    return t.as_tensor(x, dtype=t.float32)


def graph(y, s, p):
    x = y.copy().astype(float)
    x[np.arange(len(s))[:, None], :, s] = p.transpose(0, 2, 1, 3)
    delta = x[:, :, 5:10, None] - x[:, :, None, :5]
    d = norm(delta)
    ball = norm(x[:, :, :10] - x[:, :, 10:11])
    near = np.sort(d, axis=3)
    e = np.stack(
        [
            d,
            np.diff(d, axis=1, prepend=d[:, :1]),
            d - d.min(2, keepdims=True),
            d - near[:, :, :, :1],
            np.broadcast_to(ball[:, :, 5:, None], d.shape),
            np.broadcast_to(ball[:, :, None, :5], d.shape),
        ],
        -1,
    )
    team = np.concatenate(
        [
            np.sort(d.reshape(len(x), 40, 25), 2),
            np.sort(near[..., 0], 2),
            np.sort(d.min(2), 2),
            np.sort(ball, 2),
        ],
        2,
    )
    return tensor(e / 8), tensor(team / 12)


class Tactical(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(45, 32, batch_first=True)
        self.event = nn.Linear(32, 7)
        self.links = nn.Sequential(nn.Linear(38, 24), nn.SiLU(), nn.Linear(24, 1))
        self.null = nn.Linear(32, 1)

    def forward(self, e, f):
        z = self.gru(f)[0]
        links = self.links(
            t.cat([e, z[:, :, None, None].expand(-1, -1, 5, 5, -1)], -1)
        ).squeeze(-1)
        null = self.null(z)[:, :, None].expand(-1, -1, 5, -1)
        return self.event(z), t.cat([links, null], -1)


def train_event(z, p):
    s = z["ids"][:, :2]
    e, f = graph(mask(z["x"], s), s, p)
    lab = t.tensor(labels(z["edge"]))
    truth = t.tensor(z["edge"])
    # Add departure probes on development plays with all defenders visible.
    ix = np.flatnonzero((s[:950, 0] < 5) & (z["call"][:950] == 4))[:100]
    probe = z["x"][ix].copy()
    role = z["edge"][ix].copy()
    who = (role == 5).any(1).argmax(1)
    for j, d in enumerate(who):
        start = np.flatnonzero(role[j, :, d] == 5)[0]
        rim = [83 if probe[j, 0, 10, 0] > 47 else 11, 25]
        for i in np.flatnonzero(role[j, :, d] == 5):
            last = probe[j, i - 1, d + 5]
            probe[j, i, d + 5] = last + cap(np.array(rim) - last, 2.2)
    E, G = graph(mask(probe, s[ix]), s[ix], p[ix])
    L = lab[ix].clone()
    L[L == 4] = 5
    e, f, lab, truth = [
        t.cat([v[:950], a]) for v, a in zip((e, f, lab, truth), (E, G, L, truth[ix]))
    ]
    print("breakdown probes", len(ix), flush=True)
    models = []
    for seed in seeds:
        t.manual_seed(seed)
        net = Tactical()
        opt = t.optim.AdamW(net.parameters(), lr=0.009)
        for epoch in range(14):
            for ix in t.randperm(len(lab)).split(95):
                a, b = net(e[ix], f[ix])
                loss = F.cross_entropy(
                    a.flatten(0, 1),
                    lab[ix].flatten(),
                    weight=t.tensor([0.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                ) + F.cross_entropy(b.reshape(-1, 6), truth[ix].flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
        t.save(net.state_dict(), Q / f"tactical{seed}.pt")
        models.append(net.eval())
        print("tactical", seed, float(loss.detach()), flush=True)
    return models


@t.no_grad()
def signals(models, y, s, p):
    e, f = graph(y, s, p)
    a, u = map(
        lambda v: t.stack(v).softmax(-1).mean(0).numpy(),
        zip(*(m(e, f) for m in models)),
    )
    assert np.isfinite(u).all() and np.max(abs(u.sum(-1) - 1)) < 1e-5
    return a, u


def memories(h, s):
    # reset derivatives at every possession, retain position, activity, tactical preferences
    v = np.diff(h, axis=2)
    z = np.concatenate(
        [
            h.mean(2) / 50,
            norm(v).mean(2)[..., None] / 3,
            norm(np.diff(v, axis=2)).mean(2)[..., None] / 3,
            norm(h - h[:, :, :, 10:11]).mean(2)[..., None] / 30,
        ],
        -1,
    )
    d = norm(h[:, :, :, 5:10, None] - h[:, :, :, None, :5])
    role = (
        np.concatenate([d.min(3), d.min(4), np.zeros_like(d[..., 0, :1])], 3).mean(2)
        / 8
    )
    z = np.concatenate([z, role[..., None]], -1)
    return take(z, s).mean(1).reshape(len(s), -1)


ticks = np.arange(4, 40, 5)


def condition(y, s, b, h, p, a):
    opp = take(y, (s[:, :1] < 5) * 5 + np.arange(5))
    anchor = take(b, s)[:, -1]
    side = np.where(opp[..., 0].mean((1, 2)) > 47, 1.0, -1.0)
    flip = np.stack([side, side * 0 + 1], 1)
    rel = lambda x: ((x - anchor[:, None]) * flip[:, None, None] / 20).reshape(
        len(s), 40, -1
    )
    features = np.concatenate(
        [rel(p), rel(y[:, :, 10:11]), rel(opp.mean(2, keepdims=True)), a], -1
    )[:, ticks]
    return (
        tensor(
            np.c_[
                features.reshape(len(y), -1),
                memories(h, s),
                anchor.reshape(len(s), -1) / 50,
                s[:, 0] < 5,
            ]
        ),
        anchor,
        flip,
    )


def mlp(i, o):
    return nn.Sequential(
        nn.Linear(i, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, o)
    )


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


def train():
    z = load(O / "J.npz")
    pred = np.load(O / "pred.npz")
    r = np.load(O / "rows.npz")
    assert all(
        round(r[k][:, i].mean() * 100, 2) == v
        for k, i, v in [
            ("1full", 2, 45.08),
            ("2full", 1, 76.77),
            ("2full", 2, 22.75),
            ("2static", 2, 26.92),
        ]
    )
    assert not r["2full"][z["call"] == 3, 2].any()
    p = pred["2static"]
    models = train_event(z, p)
    s = z["ids"][:, :2]
    y = mask(z["x"], s)
    a, _ = signals(models, y, s, p)
    c, anchor, flip = condition(y, s, z["pre"], z["hist"], p, a)
    x = tensor(
        (
            (take(z["x"], s)[:, ticks] - anchor[:, None]) * flip[:, None, None] / 20
        ).reshape(len(s), 32)
    )
    for seed in seeds:
        t.manual_seed(seed)
        net = Gen(c.shape[1])
        opt = t.optim.AdamW(net.parameters(), lr=0.003)
        for epoch in range(68):
            for ix in t.randperm(950).split(95):
                loss = net.loss(c[ix], x[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
        t.save((c.shape[1], net.state_dict()), Q / f"gen{seed}.pt")
        print("generator", seed, float(loss.detach()), flush=True)


if __name__ == "__main__":
    train()
