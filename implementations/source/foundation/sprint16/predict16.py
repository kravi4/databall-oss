from joint16 import *
import itertools

full = "BCDEF"
arms = list(
    dict.fromkeys(
        [
            "base",
            *full,
            *[full[:i] for i in range(2, 6)],
            *[full.replace(a, "") for a in full],
        ]
    )
)


@lru_cache(None)
def fitted(s, inv):
    net = Intent(s)
    net.load_state_dict(t.load(V / f"{s}-{inv}.pt"))
    return net.eval()


@t.no_grad()
def predict(y, j, h=None, inv=True):
    ctx = memory16(h, j) if h is not None else None
    d = prepare(y, j)[0]
    vals = []
    for s in seeds:
        net = fitted(s, inv)
        vals.append(
            [
                t.cat(a)
                for a in zip(
                    *[
                        net([u[b] for u in d], ctx[b] if h is not None else None)
                        for b in t.arange(len(y)).split(144)
                    ]
                )
            ]
        )
    return [t.stack(a).mean(0) for a in zip(*vals)]


def components(y, j, old):
    base, _, _, _ = predict(y, j, None, False)
    p, z, a, d = predict(y, j)
    # behavior branch, reflection average
    b = 0.5 * (p + flip(predict(flip(y), j)[0]))
    factor = (a.softmax(1).amax(1) * (j < 5))[:, None, None]
    intent = p + factor * t.linspace(0, 1, 40)[None, :, None] * (d - p[:, -1])[:, None]
    q = dict(
        base=base,
        B=b,
        C=p,
        D=clip(intent),
        E=separate(physics(b, y, j)[:, :, None], y, t.arange(11)[None] == j[:, None])[
            :, :, 0
        ],
        anchor=old,
    )
    return q, (a, d, z)


def matrix(q):
    return t.stack([q[k] for k in ["anchor", "base", "B", "C", "D", "E"]], 2)


def mix(q, arm, pol):
    z = matrix(q)
    if arm == "base":
        return q["base"]
    mask = t.tensor([True, True, *[k in arm for k in "BCDE"]])
    if "F" not in arm:
        return z[:, :, mask][:, :, 1:].mean(2)
    w, threshold = pol
    w = w * mask
    p = (z * (w / w.sum())[None, None, :, None]).sum(2)
    dist = (p - q["anchor"]).norm(dim=-1).mean(1)
    return t.where((dist > threshold)[:, None, None], q["anchor"], p)


def fitpolicy():
    qlist = []
    true = []
    domains = []
    for i, n in enumerate(["val", "valB"]):
        x, j, h = read14(n)
        y = observed(x, j, 0)[0]
        with t.no_grad():
            old = batch(y, j, None)["A"].mean(0)
            q = components(y, j, old)[0]
        qlist.append(q)
        true.append(at(x, j))
        domains.append(t.full_like(j, i))
    y = t.cat(true)
    g = t.cat(domains)
    q = {k: t.cat([v[k] for v in qlist]) for k in qlist[0]}
    z = matrix(q)
    fit = t.arange(len(g)) % 4 != 3
    l = t.zeros(6, requires_grad=True)
    opt = t.optim.Adam([l], lr=0.06)
    for _ in range(90):
        p = (z * l.softmax(0)[None, None, :, None]).sum(2)
        err = (p - y).norm(dim=-1)
        risk = err.square().mean(1) + 8 * t.sigmoid((err.amax(1) - 5) * 2)
        obj = (
            t.stack([risk[fit & (g == i)].mean() for i in range(2)]).max()
            + 0.05 * l.square().mean()
        )
        opt.zero_grad()
        obj.backward()
        opt.step()
    w = l.detach().softmax(0)
    threshold = (p.detach() - q["anchor"]).norm(dim=-1).mean(1)[fit].quantile(0.9)
    pol = (w, threshold)
    pred = mix(q, full, pol)
    radius = (pred - y).norm(dim=-1).amax(1)[~fit].quantile(0.90)
    t.save((pol, radius), V / "policy.pt")
    save("policy", dict(weights=w, threshold=threshold, radius=radius))


if __name__ == "__main__":
    fitpolicy()
