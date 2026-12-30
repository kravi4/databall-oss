from train15 import *
import longfit, time


@t.no_grad()
def controls(y, j, cache=None):
    if cache:
        q = t.load(T / f"case{cache}0.pt")
    else:
        _, sm, base, _ = frozen(y, j)
        q = dict(
            final=base,
            smooth=sm,
            clean=base,
            refit=refpred(y, j, "refit"),
            adapted=refpred(y, j, "adapted"),
        )
        q["local"] = association(y, j, 0.65 * q["refit"] + 0.35 * base)
        q["motion"] = at(anchor14(y, masks(y, j, 1)), j)
        q["orig"] = condition(y, j, q["local"], "orig").mean(0)
        q["mixed"] = condition(y, j, q["adapted"], "mixed").mean(0)
    q["role"] = expert(y, j)
    q["fusion"] = clip(0.5 * (q["role"] + q["local"]))
    q["carrier"] = clip(snap(q["fusion"], y, j))
    delta = shift(y, -1) + shift(y, 1) - 2 * y
    group = (
        delta[:, 1:-1, :10].norm(dim=-1).flatten(1).median(1).values > 0.45
    ).long() * 2 + (j >= 5).long()
    old = apply(q, group, groups, t.load(T / "route.pt")[False][0][groups])
    a = 0.5 * (longfit.expert(y, j) + q["local"])
    ext = clip(snap(0.5 * a + 0.25 * shift(a, -1) + 0.25 * shift(a, 1), y, j))
    return dict(
        prior=old,
        extended=ext,
        diffusion=q["mixed"],
        adapted=q["adapted"],
        geo=q["local"],
    )


def physics(p, y, j):
    side = (j < 5)[:, None, None, None]
    opp = t.where(side, y[:, :, 5:10], y[:, :, :5])
    ball = y[:, :, 10]
    loose = (y[:, :, :10] - ball[:, :, None]).norm(dim=-1).amin(2) > 4
    carry = (
        loose
        & (j < 5)[:, None]
        & (ball.diff(dim=1, prepend=ball[:, :1]).norm(dim=-1) < 3.6)
    )
    with t.enable_grad():
        z = p.detach().clone().requires_grad_()
        for _ in range(9):
            v = z.diff(dim=1)
            d = (z[:, :, None] - y[:, :, :10]).norm(dim=-1)
            mark = (z[:, :, None] - opp).norm(dim=-1).amin(-1)
            loss = (
                (z - p).square().sum()
                + 0.55 * (v.norm(dim=-1) - 3.5).relu().square().sum()
                + 0.28 * (v.diff(dim=1).norm(dim=-1) - 1).relu().square().sum()
                + 0.6 * (2.5 - d).relu().square().sum()
                + 0.2 * (mark - 5).relu().square().sum()
                + 1.8 * ((z - ball).norm(dim=-1).clamp_max(8).square() * carry).sum()
            )
            z = (z - 0.085 * t.autograd.grad(loss, z)[0]).detach().requires_grad_()
    return clip(z.detach())


def batch(y, j, h):
    r = t.arange(len(j))
    d = prepare(y, j)[0]
    c = None if h is None else support(h, j)
    team = None if c is None else c.clone()
    if team is not None:
        team[:, :, 3:] = 0
    out = {}
    for tag in ["base", "A", "B", "AB", "memory"]:
        rows = []
        for s in seeds:
            net = Net(s)
            net.load_state_dict(t.load(U / f"{tag}{s}.pt"))
            for mode, ctx in (
                [("C", team), ("E", c)] if tag == "memory" else [(tag, None)]
            ):
                pred = t.cat(
                    [
                        net(*[v[k] for v in d], None if ctx is None else ctx[k])[0]
                        for k in r.split(160)
                    ]
                )
                out.setdefault(mode, []).append(pred)
    return {k: t.stack(v) for k, v in out.items()}


def features(y, j, q):
    v = y.diff(dim=1)[:, :, :10].norm(dim=-1)
    a = y.diff(dim=1).diff(dim=1)[:, :, :10].norm(dim=-1)
    ball = (y[:, :, :10] - y[:, :, 10:]).norm(dim=-1).amin(2)
    return t.stack(
        [
            (j >= 5).float(),
            v.mean((1, 2)),
            a.mean((1, 2)),
            v.std((1, 2)),
            (ball > 4).float().mean(1),
            ball.mean(1),
            y[:, :, 10].diff(dim=1).norm(dim=-1).mean(1),
            *(
                (q[k] - q["base"]).norm(dim=-1).mean(1)
                for k in ["prior", "extended", "adapted", "diffusion", "AB"]
            ),
        ],
        1,
    )


def keys(arm):
    v = ["".join(i for i in "AB" if i in arm) or "base"]
    if "C" in arm:
        v += ["C"]
    if "E" in arm:
        v += ["E"]
    if "D" in arm:
        v += ["D"]
    if "F" in arm:
        v += ["prior", "extended", "diffusion", "adapted", "geo"]
    return v


def route15(q, X, arm, policy):
    ks = keys(arm)
    z = t.stack([q[k] for k in ks], 1)
    if "F" not in arm:
        return z.mean(1)
    ref, risks, mu, sd, threshold = policy
    d = t.cdist((X - mu) / sd, ref)
    top = d.topk(36, largest=False)
    risk = t.stack([risks[k][top.indices].mean(1) for k in ks], 1)
    w = (-2.5 * risk.log()).softmax(1)
    pred = (z * w[:, :, None, None]).sum(1)
    return t.where(
        (top.values[:, -1] > threshold)[:, None, None],
        0.75 * q[ks[0]] + 0.25 * pred,
        pred,
    )


def fitroute(q, x, j, X, idx, cal):
    mu = X[idx].mean(0)
    sd = X[idx].std(0).clamp_min(0.001)
    ref = (X[idx] - mu) / sd
    rad = t.cdist(ref, ref).topk(37, largest=False).values[:, -1].quantile(0.97)
    risk = {k: loss(v[idx], at(x[idx], j[idx])) + 0.25 for k, v in q.items()}
    pol = (ref, risk, mu, sd, rad)
    pred = route15(q, X, groups, pol)
    width = (pred - at(x, j)).norm(dim=-1).amax(1)
    scale = 1 + (pred - q["base"]).norm(dim=-1).mean(1)
    return pol, (width[cal] / scale[cal]).quantile(0.91)


@t.no_grad()
def ingredients(x, j, h, name=None):
    y = observed(x, j, 0)[0]
    q = controls(y, j, name)
    rows = batch(y, j, h)
    q.update({k: v.mean(0) for k, v in rows.items()})
    q["D"] = physics(q["AB"], y, j)
    assert all(t.isfinite(a).all() for a in q.values())
    return q, features(y, j, q), rows


if __name__ == "__main__":
    for n in ["val", "valB", "original", "transfer", "hard", "zone", "follow"]:
        x, j, h = read14(n)
        p = controls(observed(x, j, 0)[0], j, n)
        if n == "original":
            assert np.allclose(
                p["prior"], np.load(T / "predoriginal0.npz")["ABCDEF"], atol=0.0001
            )
        t.save(p, U / (n + "ctrl.pt"))
        print(n, flush=True)
