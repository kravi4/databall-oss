from run import *
from generate import worker, families
import multiprocessing as mp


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


def train():
    x, j = read(0)
    truth = at(x, j)
    features = [design(x[h], j[h]) for h in t.arange(len(x)).split(250)]
    data = [t.cat(v) for v in zip(*features)]
    for seed in seeds:
        t.manual_seed(seed)
        net = Temporal()
        opt = t.optim.AdamW(net.parameters(), lr=0.003)
        for epoch in range(6):
            for ix in t.randperm(len(x)).split(128):
                pred = net(*[v[ix] for v in data])
                err = pred - truth[ix]
                loss = (err / 10).square().mean() + 0.01 * err.diff(dim=1).abs().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        t.save(net.state_dict(), W / f"supp{seed}.pt")
        print(seed, float(loss.detach()), flush=True)


@t.no_grad()
def test():
    draws = [(4400000 + i, families[2][i % 8]) for i in range(1200)]
    with mp.get_context("spawn").Pool(4) as pool:
        cases = pool.map(worker, draws)
    x = t.tensor(np.stack([c[0] for c in cases]))
    j = t.randperm(len(x), generator=t.Generator().manual_seed(1441)) % 10
    y, m = view(x, j, "0")
    b = anchor(y, m)
    new = make(y, m, j, getnet(17))
    vals = {}
    viz = dict(x=x[:2], obs=y.masked_fill(m[..., None], t.nan)[:2])
    inp = design(y, j)
    assert all(t.equal(a, b) for a, b in zip(inp, design(x, j)))
    data = t.load(W / "supp17.pt")
    for k in ["ten", "eleven", "D", "full", "temporal"]:
        rows = []
        for seed in seeds:
            if k in ["ten", "eleven", "D"]:
                p = oldpred(earlier(k, seed), y, m, b)
            else:
                p = y.clone()
                if k == "full":
                    mu, _, w, *_ = loadnew(full, seed)(new)
                    q = (mu * w.softmax(1)[:, None, :, None]).sum(2)
                else:
                    net = Temporal()
                    net.load_state_dict(t.load(W / f"supp{seed}.pt"))
                    q = net(*inp)
                    perm = t.tensor([2, 4, 0, 1, 3, 6, 5, 9, 7, 8, 10])
                    assert t.allclose(
                        q, net(*design(y[:, :, perm], perm.argsort()[j])), atol=0.001
                    )
                p[t.arange(len(x)), :, j] = q
                if seed == 17:
                    viz["old" if k == "full" else "new"] = p[:2]
                np.save(W / f"supp{k}{seed}.npy", q.numpy())
            rows.append(stats(p, x, m))
        vals[k] = np.stack(rows)
        print(k, np.sqrt(vals[k][:, :, 0].mean()), vals[k][:, :, 4].mean(), flush=True)
    np.savez(W / "supplement.npz", **vals)
    np.savez(W / "vizfollow.npz", **viz)
    np.savez(W / "fresh.npz", x=x, j=j)


if __name__ == "__main__":
    train()
    test()
