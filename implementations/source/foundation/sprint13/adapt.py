from dev import *
from expand import library


def trainmore():
    x = t.cat([t.tensor(np.load(R / "adapt.npy")), panel(0)[0][:1200]])
    j = t.randperm(len(x), generator=t.Generator().manual_seed(3991)) % 10
    y = at(x, j)
    ds = list(
        map(t.cat, zip(*[design(x[h], j[h]) for h in t.arange(len(x)).split(200)]))
    )
    for s in seeds:
        net = temporal(s).train()
        opt = t.optim.AdamW(net.parameters(), lr=0.0015)
        t.manual_seed(s)
        for _ in range(3):
            for h in t.randperm(len(x)).split(128):
                d = net(*[a[h] for a in ds]) - y[h]
                loss = d.square().mean() + 0.75 * d.norm(dim=2).topk(4).values.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        print(s, loss.detach().item(), flush=True)
        t.save(net.state_dict(), R / f"adapt{s}.pt")


@t.no_grad()
def testmore():
    x = t.tensor(np.load(R / "repeat.npy"))
    j = t.randperm(len(x), generator=t.Generator().manual_seed(3982)) % 10
    lib = library()
    extra = bank(t.tensor(np.load(R / "adapt.npy")))

    def compute(a):
        return list(
            map(
                t.cat,
                zip(*[features(x[h], j[h], a) for h in t.arange(len(x)).split(120)]),
            )
        )

    f, o, p, std, g, l, *_ = compute(lib)
    u = compute(t.cat([lib, extra]))[2] * g[:, None] + center
    scores = {}
    for s in seeds:
        q = {}
        q["integrated"], q["temporal"] = bench(x, j, W, s)
        d = (f, o, p, std, g, l, (q["temporal"] - center) * g[:, None], None, None)
        cp = t.load(R / f"plushead{s}.pt")
        q["full"] = (
            head(d, design13(d, cp[True])[0], six, cp[six])[0] * g[:, None] + center
        )
        net = Temporal()
        net.load_state_dict(t.load(R / f"adapt{s}.pt"))
        a = q["adapt"] = net(*design(x, j))
        delta = u - a
        corr = delta * (3 / delta.norm(dim=2, keepdim=True).clamp_min(3)) * 0.65
        b = a + corr
        q["blend"] = 0.25 * shift(b, -1) + 0.5 * b + 0.25 * shift(b, 1)
        for k, v in q.items():
            scores.setdefault(k, []).append(score(v, x, j))
        np.savez(R / f"more{s}", **q, j=j)
        if s == 17:
            z = x[:2].clone()
            z[t.arange(2), :, j[:2]] = t.nan

            def show(k):
                a = z.clone()
                a[t.arange(2), :, j[:2]] = q[k][:2]
                return a

            np.savez(
                R / "viz7", x=x[:2], obs=z, old=show("temporal"), new=show("blend")
            )
    scores = {k: np.stack(v) for k, v in scores.items()}
    out = {k: agg(v) for k, v in scores.items()}
    out["ci"] = paired(scores["blend"].mean(0), scores["temporal"].mean(0))
    out["each"] = [agg(v[None]) for v in scores["blend"]]
    dump("more", out)
    print(out)


if __name__ == "__main__":
    trainmore()
    testmore()
