import sys, os, hashlib, json

sys.path.insert(0, "../sprint14")
from route import *
from assoc import association, condition

U = Path(os.environ["U"])
t.set_num_threads(3)


def save(name, d):
    Path("evidence/" + name + ".json").write_text(
        json.dumps(d, indent=2, default=lambda a: a.tolist())
    )


def source(a, b):
    x, j, _ = read14(a)
    v, k, h = read14(b)
    return (
        t.cat((x, v)),
        t.cat((j, k)),
        t.cat((t.zeros(len(x), *h.shape[1:]), h)),
        t.cat((t.zeros_like(j), t.ones_like(k))),
    )


def randomize(x, s):
    g = t.Generator().manual_seed(s)

    def u(*dims):
        return t.rand(len(x), 1, *dims, generator=g)

    # playback pace and coaching width, player range and reaction noise
    ix = (t.arange(40)[None] * (0.77 + 0.23 * u())).round().long()
    z = x[t.arange(len(x))[:, None], ix]
    z = (z - center) * (0.91 + 0.18 * u(1, 2)) + center
    z += t.sin(t.linspace(0, 3.14, 40)[None, :, None, None]) * (u(11, 2) - 0.5) * 3
    # interpolate into a rotating zone or a trap
    defn = z[:, :, 5:10]
    blend = (
        t.sigmoid((t.arange(40)[None, :, None, None] - 8 - 22 * u(1, 1)) / 4)
        * u(1, 1)
        * 0.30
    )
    defn += blend * (t.where(u(1, 1) < 0.5, defn.roll(1, 2), z[:, :, 10:]) - defn)
    return t.minimum(z.clamp_min(0), t.tensor([94.0, 50.0]))


def support(h, j):
    r = t.arange(len(j))
    p = h[r, :, :, j]
    opp = t.where((j < 5)[:, None, None, None, None], h[:, :, :, 5:10], h[:, :, :, :5])
    speed = h.diff(dim=2).norm(dim=-1)
    dist = (p[:, :, :, None] - opp).norm(dim=-1)
    # pooled support and player-specific evidence
    team = t.stack(
        [
            speed.mean((1, 2, 3)),
            speed.std((1, 2, 3)),
            h[:, :, :, :10, 1].std(3).mean((1, 2)) / 10,
        ],
        1,
    )
    idv = t.stack(
        [
            p.diff(dim=2).norm(dim=-1).mean((1, 2)),
            (p - h[:, :, :, 10]).norm(dim=-1).mean((1, 2)) / 20,
            p[:, :, :, 1].mean((1, 2)) / 25,
        ],
        1,
    )
    return t.cat(
        [
            team[:, None].expand(-1, 5, -1),
            idv[:, None].expand(-1, 5, -1),
            dist.mean((1, 2))[:, :, None] / 15,
            dist.std((1, 2))[:, :, None] / 10,
        ],
        2,
    )


class Net(Temporal):
    def __init__(self, s):
        super().__init__()
        self.load_state_dict(model(s).state_dict())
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


def loss15(net, d, y, dom, c, inv):
    p, z = net(*d, c)
    e = (p - y).norm(dim=-1)
    l = (
        e.square().mean()
        + 2 * e.topk(4).values.mean()
        + 3 * t.sigmoid((e.amax(1) - 5) * 2).mean()
    )
    if inv and min(dom.sum(), len(dom) - dom.sum()) > 2:
        # gradient reversal leaves classifier descent intact
        ce = F.cross_entropy(net.domain(2 * z.detach() - z), dom)
        cov = [t.cov(z[dom == i].T) for i in (0, 1)]
        alt = net(d[0] + 0.02 * t.randn_like(d[0]), *d[1:], c)[1]
        contrast = F.cross_entropy(
            F.normalize(z) @ F.normalize(alt).T / 0.08, t.arange(len(z))
        )
        l = l + 0.35 * contrast + 0.15 * (cov[0] - cov[1]).square().mean() + 0.6 * ce
    return l


def fit():
    x, j, h, dom = source("fit", "trainB")
    for s in seeds:
        for tag in ["base", "A", "B", "AB", "memory"]:
            t.manual_seed(s)
            net = Net(s)
            opt = t.optim.AdamW(net.parameters(), lr=0.001)
            for epoch in range(4):
                jj = (j + 3 * epoch) % 10
                use = "A" in tag or tag == "memory"
                v = randomize(x, s + epoch) if use and epoch % 2 else x
                y = observed(v, jj, 0)[0]
                if use and epoch == 1:
                    y += t.randn_like(y) * 0.18
                d, _ = prepare(y, jj)
                c = support(h, jj)
                c *= t.rand(len(c), 1, 1) > 0.25
                c[:, :, 3:] *= t.rand(len(c), 1, 1) > 0.3
                for k in t.randperm(len(j)).split(128):
                    l = loss15(
                        net,
                        [a[k] for a in d],
                        at(v[k], jj[k]),
                        dom[k],
                        c[k] if tag == "memory" else None,
                        "B" in tag or tag == "memory",
                    )
                    opt.zero_grad()
                    l.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
            t.save(net.state_dict(), U / f"{tag}{s}.pt")
            print(s, tag, float(l.detach()), flush=True)


if __name__ == "__main__":
    fit()
