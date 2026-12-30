from observe import *


# local path matching at regular centers. Use provisional temporal location to resolve ambiguity.
@lru_cache(None)
def atlas():
    return bank(t.cat([t.tensor(np.load(R / "adapt.npy")), read14("fit")[0]]))


def refine(y, j, q):
    lib = atlas()
    r = t.arange(len(y))
    mask = t.arange(11) == j[:, None]
    z, order, g = canonical(y, mask)
    role = order.argsort()[r, j]
    z[r, :, role] = (q - center) * g[:, None] + center

    def patch(tick):
        ticks = (tick + t.arange(-6, 7, 3)).clamp(0, 39)
        a = z[:, ticks] - center
        b = (lib[:, ticks] - center).flatten(1)
        weight = t.ones_like(a)
        weight[r, :, role] = 1.6
        weight[:, :, 10] = 0.8
        w = weight.flatten(1)
        d = w @ b.square().T - 2 * (w * a.flatten(1)) @ b.T
        cost, idx = d.topk(16, largest=False)
        cand = lib[idx, :, role[:, None]]
        prob = (-cost / 175).softmax(1)
        return (cand * prob[:, :, None, None]).sum(1)

    ticks = t.arange(0, 41, 5)
    row = t.stack([patch(tick) for tick in ticks], 1)
    w = (1 - (ticks[:, None] - t.arange(40)).abs() / 5).relu()
    zhat = (row * w[None, :, :, None]).sum(1)
    pred = (zhat - center) * g[:, None] + center
    # guard against unsupported paths
    delta = pred - q
    return q + delta * (3.5 / delta.norm(dim=-1, keepdim=True).clamp_min(3.5)) * 0.84


def association(y, j, q):
    prior = t.cat([refine(y[h], j[h], q[h]) for h in t.arange(len(y)).split(200)])
    return clip(snap(prior, y, j))


def condition(y, j, baseline, tag):
    n = len(j)
    r = t.arange(n)
    m = masks(y, j, 1)
    a = y.clone()
    a[r, :, j] = baseline
    dist = []
    for seed in seeds:
        joint = t.cat(
            [sample14(y[h], m[h], a[h], seed, tag, 2) for h in r.split(180)], 1
        )
        dist.extend([at(v, j) for v in joint])
    return t.stack(dist)


def makecase(name, level=0):
    st = time.monotonic()
    x, j, h = read14(name)
    y, m = observed(x, j, level)
    # all models receive the same neutral gap-filled data for incidental missing observations
    raw = anchor14(y, m).masked_fill(m.all(1)[:, None, :, None], 0) if level else y
    z = clean(y, m) if level else y
    integ, sm, base, near = frozen(raw, j)
    vals = {"integrated": integ.mean(0), "smooth": sm, "final": base, "nearest": near}
    vals["clean"] = frozen(z, j)[2] if level else base
    for tag in ["refit", "adapted"]:
        vals[tag] = refpred(z, j, tag)
    q = 0.65 * vals["refit"] + 0.35 * vals["clean"]
    vals["local"] = association(z, j, q)
    vals["rawlocal"] = (
        association(raw, j, 0.65 * refpred(raw, j, "refit") + 0.35 * base)
        if level
        else vals["local"]
    )
    vals["motion"] = anchor14(z, masks(x, j, 1))[t.arange(len(j)), :, j]
    if h is not None:
        for k in (1, 2, 3):
            vals[f"h{k}"] = remember(h, z, j, k)
        vals["shuffled"] = remember(h.roll(1, 0), z, j, 3)
    for tag, prior in [("orig", vals["local"]), ("mixed", vals["adapted"])]:
        paths = condition(z, j, prior, tag)
        vals[tag] = paths.mean(0)
        vals[tag + "Spread"] = paths.std(0)
        t.save(paths, T / f"draws{name}{level}{tag}.pt")
    assert all(t.isfinite(v).all() for v in vals.values())
    t.save(vals, T / f"case{name}{level}.pt")
    print(name, level, time.monotonic() - st, flush=True)


if __name__ == "__main__":
    for n, l in [("val", 0), ("val", 1), ("valB", 0), ("valB", 1)]:
        makecase(n, l)
