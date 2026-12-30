import sys

sys.path.insert(0, "../sprint18")
from filter18 import *

L = Path(os.environ["L"])
arms = [
    "plain",
    "equiv",
    "align",
    "risk",
    "group",
    "ea",
    "ear",
    "all",
    "noeq",
    "noalign",
    "norisk",
    "nogroup",
    "single",
    "noD",
    "noE",
    "noB",
]


def reorder(x, j, seed):
    n = len(j)
    gen = t.Generator().manual_seed(seed)
    perm = t.cat(
        [t.rand(n, 5, generator=gen).argsort(1) + i for i in (0, 5)]
        + [t.full((n, 1), 10)],
        1,
    )
    z = x.gather(2, perm[:, None, :, None].expand_as(x))
    inv = perm.argsort(1)
    assert t.equal(z.gather(2, inv[:, None, :, None].expand_as(x)), x)
    return z, inv[t.arange(n), j]


def dist(z):
    return z.square().sum(-1).sqrt()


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


def generate_train(seed):
    n = 320
    x, j, c, _, _ = fixture(n, 31000 + seed)
    x[:, :, 9, 1] = t.where(c == 4, 25.0, x[:, :, 9, 1])
    parts = [read14(k)[:2] for k in ("fit", "trainB")] + [(x, j)]
    X, Jj = [t.cat([v[:n] for v in row]) for row in zip(*parts)]
    x, j = reorder(X, Jj, 40000 + seed)
    assert len(x) == 3 * n
    f, q, g, *_ = geometry(observed(x, j, 0)[0], j)
    return f, q, (at(x, j) - t.tensor([47.0, 25.0])) * g[:, None]


def train(seed):
    f, q, target = generate_train(seed)
    for arm in arms:
        t.manual_seed(seed)
        net = Graph(arm)
        opt = t.optim.AdamW(net.parameters(), lr=0.008)
        for epoch in range(4):
            for a in t.randperm(320).split(64):
                ix = t.cat([a, a + 320, a + 640]) if arm != "single" else a
                p, h = net(f[ix], q[ix])
                u = (p - target[ix]).square().sum(2).mean(1)
                loss = u.mean()
                active = arm in [
                    "all",
                    "noB",
                    "noD",
                    "noE",
                    "noeq",
                    "noalign",
                    "norisk",
                    "nogroup",
                ]
                if (active and arm != "noeq") or arm in ["equiv", "ea", "ear"]:
                    perm = t.randperm(5)
                    rp = net(f[ix][:, :, perm], q[ix][:, :, perm])[0]
                    loss = loss + 10 * (p - rp).square().mean()
                if (active and arm != "noalign") or arm in ["align", "ea", "ear"]:
                    loss = loss + 25 * h.view(3, -1, 16).mean(1).var(0).mean()
                if (active and arm != "norisk") or arm in ["risk", "ear"]:
                    loss = loss + 0.12 * u.topk(19).values.mean()
                if (active and arm != "nogroup") or arm == "group":
                    loss = loss + 0.25 * u.reshape(3, -1).mean(1).max()
                opt.zero_grad()
                loss.backward()
                opt.step()
        t.save(net.state_dict(), L / f"{arm}{seed}.pt")
        print(arm, float(loss.detach()), flush=True)


@t.no_grad()
def estimate(y, j, menu):
    f, q, g, local, cost = geometry(y, j)
    preds = {}
    for arm in menu:
        net = Graph(arm)
        ps = []
        for seed in seeds:
            net.load_state_dict(t.load(L / f"{arm}{seed}.pt"))
            ps.append(net(f, q)[0])
        p = t.stack(ps).mean(0)
        smooth = F.avg_pool1d(
            F.pad(p.transpose(1, 2), (2, 2), mode="replicate"), 5, 1
        ).transpose(1, 2)
        preds[arm] = clip(t.tensor([47.0, 25.0]) + smooth * g[:, None])
    return preds


if __name__ == "__main__":
    train(int(sys.argv[1]))
