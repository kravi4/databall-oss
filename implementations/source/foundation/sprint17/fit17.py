from plays17 import *


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, m))


@t.no_grad()
def encode(x, j):
    y = observed(x, j, 0)[0]
    d = prepare(y, j)[0]
    prior = []
    for s in seeds:
        net = Net(s)
        net.load_state_dict(t.load(U / f"A{s}.pt"))
        prior.append(
            t.cat([net(*[z[b] for z in d])[0] for b in t.arange(len(x)).split(150)])
        )
    p = t.stack(prior).mean(0)
    # pooled opponent features, ball and inferred state
    f = d[0]
    g = d[2]
    token = t.cat(
        [
            f.mean(2),
            f.amax(2),
            f.amin(2),
            (p - center) * g[:, None] / 30,
            (y[:, :, 10] - p) * g[:, None] / 20,
        ],
        2,
    )
    return token, p, g


def source17(seed):
    with np.load(J / f"plays{seed}.npz") as f:
        return [
            t.tensor(f[k])
            for k in ["x", "j", "strategy", "calls", "start", "end", "alternative"]
        ]


def knot(p):
    return p[:, [0, 9, 19, 29, 39]].flatten(1)


def decode(v):
    return F.interpolate(
        v.reshape(-1, 5, 2).transpose(1, 2), size=40, mode="linear", align_corners=True
    ).transpose(1, 2)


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


def train17(seed):
    t.manual_seed(seed)
    x, j, G, a, b, c, v = source17(1701)
    f, p, g = encode(x, j)
    alt, pa, _ = encode(v, j)
    target = knot((at(x, j) - p) * g[:, None] / 6)
    other = knot((at(v, j) - pa) * g[:, None] / 6)
    for cf in (False, True):
        t.manual_seed(seed)
        net = World()
        opt = t.optim.AdamW(net.parameters(), lr=0.003)
        for ep in range(16):
            for i in t.randperm(len(j)).split(125):
                h, game, l, r, clock, direct, path = net(f[i])
                z = target[i]
                rec = lambda pred: (pred - z).square().mean()
                loss = (
                    F.cross_entropy(game, G[i])
                    + F.cross_entropy(l, a[i, 0])
                    + F.cross_entropy(r, a[i, 1] - 5)
                    + ((clock - t.cat([b[i], c[i]], 1)) / 8).square().mean()
                )
                loss += (
                    rec(path) + rec(direct) + (h[:, -2:] - z[:, -2:]).square().mean()
                )
                if cf:
                    hv, gv, lv, rv, _, _, pv = net(alt[i])
                    loss += (
                        0.5 * F.cross_entropy(lv, (a[i, 0] + 1) % 5)
                        + 0.4 * (gv - game).square().mean()
                        + 0.5 * ((pv - path) - (other[i] - z)).square().mean()
                    )
                h = h.detach()
                mu, lp, sd = net.branches(h)
                loss -= (
                    t.logsumexp(
                        lp
                        - 10 * sd.log()
                        - 0.5 * ((mu - z[:, None]) / sd[:, :, None]).square().sum(2),
                        1,
                    ).mean()
                    * 0.08
                )
                m, s = net.post(t.cat([h, z], 1)).chunk(2, 1)
                s = s.clamp(-4, 2)
                loss += (
                    rec(net.gen(t.cat([h, m + s.exp() * t.randn_like(m)], 1)))
                    + 0.02 * (m.square() + (2 * s).exp() - 2 * s - 1).mean()
                )
                u = t.rand(len(z), 1) * 0.98 + 0.01
                e = t.randn_like(z)
                loss += (
                    (net.noise(t.cat([h, u, u.sqrt() * z + (1 - u).sqrt() * e], 1)) - e)
                    .square()
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        t.save(net.state_dict(), J / f"net{seed}-{cf}.pt")
        print(seed, cf, float(loss.detach()), flush=True)


if __name__ == "__main__":
    train17(int(sys.argv[1]))
