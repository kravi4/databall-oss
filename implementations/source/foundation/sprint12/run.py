from checks import *


def stats(p, x, m):
    first = ((p - x).norm(dim=-1) > 5) & m
    return np.column_stack(
        [metrics(p, x, m), t.where(first.any(2), t.arange(40), 40).amin(1).numpy()]
    )


def intervals(mu, sd, wt, x, m):
    # sample two independent paths and average the proper energy score
    pr = wt.softmax(-1)
    avg = (mu * pr[:, None, :, None]).sum(2)
    std = (
        (
            ((mu - avg[:, :, None]).square() + sd[..., None].square())
            * pr[:, None, :, None]
        )
        .sum(2)
        .sqrt()
    )
    ratio = (((avg - x).abs() / std) * m[..., None]).flatten(1).amax(1)
    err = (((mu - x[:, :, None]).square().sum(3)) * m[:, :, None]).sum(1) / m.sum(
        1, keepdim=True
    )

    def draw():
        k = t.multinomial(pr, 1)[:, 0]
        return (
            mu[t.arange(len(k)), :, k]
            + sd[t.arange(len(k)), :, k, None] * t.randn_like(x)
        ) * m[..., None]

    def dist(u, v):
        return (u - v).flatten(1).norm(dim=1) / m.sum(1).sqrt()

    energy = 0
    for _ in range(12):
        a = draw()
        b = draw()
        energy += dist(a, x * m[..., None]) - 0.5 * dist(a, b)
    return t.stack(
        [
            ratio,
            (std * m[..., None]).sum((1, 2)) / (2 * m.sum(1)),
            energy / 12,
            err.amin(1),
            err.gather(1, pr.argmax(1, keepdim=True))[:, 0],
        ],
        1,
    ).numpy()


@t.no_grad()
def evaluate(name):
    x, y, m, j = data(name)
    n = len(x)
    b = anchor(y, m)
    r, slots = t.where(m.any(1))
    forecast = name.endswith("forecast")
    scores = {}
    timing = {}
    image = dict(x=x[:2], obs=y.masked_fill(m[..., None], t.nan)[:2])
    st = time.monotonic()
    for k, p in classical(y, m, b).items():
        if forecast and k in ("smooth", "linear"):
            continue
        scores[k] = stats(p, x, m)[None]
    timing["classical"] = time.monotonic() - st
    for k in ["ten", "eleven", "D", "reTen", "reEleven", "reD"]:
        st = time.monotonic()
        rows = []
        for s in seeds:
            if k.startswith("re"):
                net = Net() if k == "reTen" else Rel("D" if k == "reD" else "ABCDEF")
                file = (
                    W / f"refit{s}.pt"
                    if k == "reTen"
                    else W
                    / "refit11"
                    / f'{net.code if hasattr(net,"code") else ("D" if k=="reD" else "ABCDEF")}{s}.pt'
                )
                net.load_state_dict(t.load(file)["model"])
                net.eval()
            else:
                net = earlier(k, s)
            p = oldpred(net, y, m, b)
            rows.append(stats(p, x, m))
            if k == "eleven" and s == 17:
                image["old"] = p[:2]
        label = "priorD" if k == "D" else k
        timing[label] = time.monotonic() - st
        scores[label] = np.stack(rows)
    model = getnet(17)
    st = time.monotonic()
    batches = [
        make(y[r[h]], m[r[h]], slots[h], model) for h in t.arange(len(r)).split(250)
    ]
    d = [t.cat(seq) for seq in zip(*batches)]
    timing["features"] = time.monotonic() - st
    diag = []
    probs = []
    for code in (
        arms
        if name == "zero"
        else ["future", "ABCDEG", full] if forecast else [full, "ABCDEG"]
    ):
        st = time.monotonic()
        rows = []
        for s in seeds:
            net = loadnew(code, s)
            mu, sd, l, z, alpha, _ = net(d)
            wt = t.zeros(n, 3).index_add_(0, r, l) / t.bincount(r)[:, None]
            avg = (mu * wt[r].softmax(-1)[:, None, :, None]).sum(2)
            p = y.clone()
            p[r, :, slots] = t.where(d[4][..., None], avg, d[2])
            assert t.isfinite(p).all()
            rows.append(stats(p, x, m))
            if code == ("future" if forecast else full):
                if s == 17:
                    image["new"] = p[:2]
                np.save(W / f"p_{name}_{s}.npy", p.numpy())
                if name in ("valzero", "zero"):
                    diag.append(diagnostics(z.flatten(0, 1)))
                    t.manual_seed(s)
                    probs.append(intervals(mu, sd, l, at(x, j), d[4]))
                    np.savez(
                        W / f"paths{name}{s}.npz",
                        means=mu.numpy(),
                        sd=sd.numpy(),
                        weights=l.numpy(),
                        anchors=alpha.numpy(),
                    )
        scores[
            "new" if code == "future" or (code == full and not forecast) else code
        ] = np.stack(rows)
        timing[code] = time.monotonic() - st
    if probs:
        np.savez(W / f"prob{name}.npz", prob=probs, diag=diag)
    np.savez(W / f"cases{name}.npz", **scores)
    np.savez(W / f"viz{name}.npz", **image)
    return timing


if __name__ == "__main__":
    timings = {}
    for mode in [
        "valzero",
        "valforecast",
        "prior",
        "legacy",
        "remap",
        "double",
        "delay",
        "bridge",
        "forecast",
        "zero",
    ]:
        timings[mode] = evaluate(mode)
        dump("runtime", timings)
        print(mode, flush=True)
