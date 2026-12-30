from infer15 import *
from identity import metrics_id, gathertracks
import subprocess


def prep_policy():
    p = []
    idx = []
    cal = []
    off = 0
    for n in ["val", "valB"]:
        x, j, h = read14(n)
        q, X, _ = ingredients(x, j, None, n)
        p.append((q, x, j, X))
        cut = 3 * len(j) // 4
        idx.extend(range(off, off + cut))
        cal.extend(range(off + cut, off + len(j)))
        off += len(j)
    q = {k: t.cat([a[0][k] for a in p]) for k in p[0][0]}
    pol = fitroute(q, *[t.cat(v) for v in list(zip(*p))[1:]], idx, cal)
    t.save(pol, U / "policy.pt")
    save("policy", dict(cal=len(cal), fit=len(idx), radius=pol[0][-1], factor=pol[1]))


def report(x, j, h, n):
    start = time.monotonic()
    q, X, rows = ingredients(x, j, None, None if n == "C" else n)
    pol, factor = t.load(U / "policy.pt")
    preds = {arm: route15(q, X, arm, pol) for arm in arms14}
    preds.update({k: v for k, v in q.items() if k not in preds})
    preds["physical"] = q["D"]
    if h is not None:
        contextual = dict(q)
        b = batch(observed(x, j, 0)[0], j, h)
        for key in ["C", "E"]:
            contextual[key] = b[key].mean(0)
        for arm in ["C", "E", "ABCDEF", "ABDEF", "ABCDF"]:
            preds["history" + arm] = route15(contextual, X, arm, pol)
        preds["signature"] = contextual["E"]
        preds["team"] = contextual["C"]
    for s, z in zip(seeds, rows["AB"]):
        preds["seed" + str(s)] = z
    elapsed = time.monotonic() - start
    scores = {k: score(v, x, j) for k, v in preds.items()}
    assert all(np.isfinite(v).all() for v in scores.values())
    tab = {k: agg(v[None]) for k, v in scores.items()}
    y, m = observed(x, j, 0)
    z = preds[groups]
    truth = at(x, j)
    err = (z - truth).norm(dim=-1)
    assert abs(float((err.amax(1) <= 5).float().mean()) - tab[groups][4]) < 1e-6
    width = factor * (1 + (z - q["base"]).norm(dim=-1).mean(1))
    ref, _, mu, sd, threshold = pol
    dist = t.cdist((X - mu) / sd, ref).topk(36, largest=False).values[:, -1]
    fallback = dist > threshold
    out = dict(
        n=len(j),
        seconds=elapsed,
        metrics=tab,
        paired={
            k: paired(scores[groups], scores[k])
            for k in ["prior", "extended", "base", "AB"]
        },
        coverage=(err.amax(1) <= width).float().mean(),
        radius=width.mean(),
        fallback=fallback.float().mean(),
        sides={
            str(i): agg(scores[groups][(j // 5 == i).numpy()][None]) for i in (0, 1)
        },
        accel={
            k: float((preds[k].diff(dim=1).diff(dim=1).norm(dim=-1) * 25).mean())
            for k in ["AB", "physical", groups]
        },
        strictCount=int((err.amax(1) <= 5).sum()),
    )
    save(n, out)
    np.savez(U / f"{n}rows.npz", **scores)
    np.savez(U / f"{n}pred.npz", **{k: v.numpy() for k, v in preds.items()})
    ix = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        a = x[ix].clone()
        a[t.arange(2), :, j[ix]] = preds[k][ix]
        return a

    np.savez(
        U / f"vis{n}.npz",
        x=x[ix],
        obs=y[ix].masked_fill(m[ix, :, :, None], t.nan),
        old=scene("prior"),
        new=scene(groups),
        indices=ix,
    )
    print(n, tab[groups], elapsed, flush=True)


def pairtest(n):
    x, j, h = read14(n)
    x, j = x[:120], j[:120]
    ids = j[:, None] // 5 * 5 + (j[:, None] + t.arange(2)) % 5
    m = (
        t.zeros(len(j), 11, dtype=t.bool)
        .scatter_(1, ids, True)[:, None]
        .expand(-1, 40, -1)
    )
    y = x.masked_fill(m[..., None], 0)
    true = gathertracks(x, ids)
    out = {}
    for mode in ["cold", "linked"] if h is not None else ["cold"]:
        p = y.clone()
        for i in range(2):
            k = ids[:, i]
            r = t.arange(len(x))
            a = y.clone()
            a[r, :, ids[:, 1 - i]] = y[:, :, :10].sum(2) / 8
            b = batch(a, k, h[:120] if mode == "linked" else None)
            p[r, :, k] = b["E" if mode == "linked" else "AB"].mean(0)
        z = gathertracks(p, ids)
        cross = (true[:, :, 0] - true[:, :, 1]).norm(dim=-1).amin(1) < 5
        out[mode] = dict(
            metrics=agg(stats(p, x, m)[None]),
            identity=metrics_id(z, true),
            cross=int(cross.sum()),
            crossID=metrics_id(z[cross], true[cross]) if cross.any() else None,
        )
    save(n + "pair", out)


def unlock():
    subprocess.run(
        ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    a = U / "sealed.npz"
    assert (
        hashlib.sha256(a.read_bytes()).hexdigest()
        == json.loads(Path("evidence/seal.json").read_text())["sha256"]
    )
    (U / "opened").touch(exist_ok=False)
    with np.load(a) as data:
        x, j, h = [t.tensor(data[k]) for k in ["x", "j", "h"]]
    assert (
        j.numpy() == json.loads(Path("evidence/seal.json").read_text())["masks"]
    ).all()
    report(x, j, h, "C")


if __name__ == "__main__":
    t.set_grad_enabled(False)
    if sys.argv[1] == "policy":
        prep_policy()
    elif sys.argv[1] == "sources":
        for n in ["original", "transfer", "follow", "hard", "zone"]:
            report(*read14(n), n)
        for n in ["original", "transfer"]:
            pairtest(n)
    elif sys.argv[1] == "seal":
        unlock()
