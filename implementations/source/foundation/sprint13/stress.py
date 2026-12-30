from expand import *
from dev import *


def gap(x, j, lib, online):
    n = len(x)
    r = t.arange(n)
    m = (t.arange(11) == j[:, None])[:, None] & (
        (t.arange(40) >= 8) & (t.arange(40) < 32)
    )[None, :, None]
    y = x.masked_fill(m[..., None], 0)
    z, order, g = canonical(y, m[:, 0])
    valid = ~m.gather(2, order[:, None].expand_as(m))
    a = (z - center) * valid[..., None]

    def predict(stop):
        u = a[:, :stop:3].flatten(1)
        v = (lib[:, :stop:3] - center).flatten(1)
        cost = (
            valid[:, :stop:3].float().flatten(1)
            @ (lib[:, :stop:3] - center).square().sum(-1).flatten(1).T
            - 2 * u @ v.T
        )
        d, id = cost.topk(12, largest=False)
        path = lib[id, :, order.argsort()[r, j][:, None]]
        return (path * (-d / 300).softmax(1)[:, :, None, None]).sum(1)

    p = (
        predict(40)
        if not online
        else t.stack([predict(k + 1)[:, k] for k in range(8, 32)], 1)
    )
    if not online:
        p = p[:, 8:32]
    y[r, 8:32, j] = (p - center) * g[:, None] + center
    return y, m


def audit_hidden(x, j, lib):
    r = t.arange(len(x))
    pert = x.clone()
    pert[r, :, j] = 10000
    perm = t.tensor([2, 0, 4, 3, 1, 7, 9, 8, 5, 6, 10])
    errs = []
    for s in seeds:

        def infer(x, j):
            a = features(x, j, lib)
            f, o, p, std, g, l = a[:6]
            b = (temporal(s)(*design(x, j)) - center) * g[:, None]
            d = (f, o, p, std, g, l, b, None, None)
            cp = t.load(R / f"plushead{s}.pt")
            z = design13(d, cp[True])[0]
            return head(d, z, six, cp[six])[0] * g[:, None] + center

        with t.no_grad():
            base = infer(x, j)
            assert t.equal(base, infer(pert, j))
            err = float((base - infer(x[:, :, perm], perm.argsort()[j])).abs().max())
            assert err < 0.002, err
            errs.append(err)
    return errs


def run():
    lib = library()
    x, j, _ = panel(3)
    out = {"perm": audit_hidden(x[:72], j[:72], lib)}
    n = 240
    x = x[:n]
    j = j[:n]
    r = t.arange(n)
    g = t.Generator().manual_seed(834)
    others = (j // 5)[:, None] * 5 + (j[:, None] % 5 + t.arange(5)) % 5
    across = (others + 5) % 10
    both = t.stack([others, across], -1).flatten(1)
    stored = {}
    for k in range(1, 6):
        for name, idx in [("same", others), ("mixed", both)]:
            if k == 1 and name == "mixed":
                continue
            m = t.zeros(n, 11, dtype=t.bool)
            m.scatter_(1, idx[:, :k], True)
            pq, w, _, _ = joint(x, m, lib)
            mm = m[:, None].expand(-1, 40, -1)
            expected = (pq * w[:, :, None, None, None]).sum(1)
            # medoid under path loss, draw a uniformly random identity within each unobserved team
            ix = (pq - expected[:, None]).square().sum((2, 3, 4)).argmin(1)
            p = pq[r, ix]
            rows = []
            for s in seeds:
                g.manual_seed(s)
                a = p.clone()
                for row in range(n):
                    for offset in [0, 5]:
                        who = t.where(m[row, offset : offset + 5])[0] + offset
                        a[row, :, who] = p[
                            row, :, who[t.randperm(len(who), generator=g)]
                        ]
                rows.append(stats(a, x, mm))
                stored[f"{name}{k}_{s}"] = a.numpy()
            out[f"{name}{k}"] = agg(np.stack(rows))
            if k == 3 and name == "mixed":
                np.savez(
                    R / "viz5",
                    x=x[:2],
                    obs=x[:2].masked_fill(mm[:2, ..., None], t.nan),
                    old=expected[:2],
                    new=a[:2],
                )
    online, m = gap(x, j, lib, True)
    offline, _ = gap(x, j, lib, False)
    noisy = x.clone()
    noisy[:, 20:] = 100
    assert t.equal(online[:12, :20], gap(noisy[:12], j[:12], lib, True)[0][:, :20])
    assert t.equal(offline, gap(x.masked_fill(m[..., None], -500), j, lib, False)[0])
    for name, p in [("causal", online), ("offline", offline)]:
        a = stats(p, x, m)
        a[:, 6] -= 8
        out[name] = agg(a[None])
        stored[name] = p.numpy()
    np.savez(
        R / "viz6",
        x=x[:2],
        obs=x[:2].masked_fill(m[:2, ..., None], t.nan),
        old=online[:2],
        new=offline[:2],
    )
    np.savez_compressed(R / "stress", **stored)
    dump("stress", out)
    print(out)


if __name__ == "__main__":
    run()
