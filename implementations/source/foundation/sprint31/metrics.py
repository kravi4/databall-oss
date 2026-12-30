from sweep import *


def failure(d):
    t = np.arange(d.shape[1])[None]
    return (t - np.maximum.accumulate(np.where(d, -1, t), axis=1)).max(1)


def interval(a):
    return np.percentile(a, [2.5, 97.5], 0)


def estimate(e, d, index):
    peak = e.max((1, 2))
    point = np.stack(
        [
            (peak <= 5) * 100.0,
            d.mean(1) * 100,
            peak,
            (e <= 5).mean((1, 2)) * 100,
            (e**2).mean((1, 2)),
        ],
        1,
    )
    v = point.mean(0)
    v[2] = np.sort(peak)[-120:].mean()
    v[-1] = np.sqrt(v[-1])
    sample = point[index].mean(1)
    sample[:, 2] = np.partition(peak[index], 1080, axis=1)[:, 1080:].mean(1)
    sample[:, -1] = np.sqrt(sample[:, -1])
    return v, sample


if __name__ == "__main__":
    lock = json.load(open("evidence/predictions.json"))
    assert len(lock) == 40 and all(sha(R / k) == v for k, v in lock.items())
    G = np.load(R / "groups.npz")
    T = np.load(R / "R.npy", mmap_mode="r")
    ids = G["ids"]
    y = T[:, grid + 50, :10]
    truth = pair(y, ids)
    assert truth.shape == (1200, 40, 2, 2)
    p = defaultdict(list)
    trace = defaultdict(list)
    d = defaultdict(list)
    seen = []
    banks = []
    scales = []
    for i in range(0, 1200, 30):
        z = np.load(R / f"out{i}.npz")
        s = ids[i : i + 30]
        h, vis, uv = diagnostic(R, i)
        seen.append(np.take_along_axis(vis, s[:, None, :], 2))
        for k in arms:
            p[k].append(pair(z[k], s))
        banks.append(np.stack([pair(b, s) for b in z["bank"]]))
        scales.append(np.take_along_axis(z["radius"], s[:, None, :], 2))
        for k in ("Q", "C", "D", "CD"):
            d[k].append(
                norm(
                    geo.project(z["cam" + k], uv) - T[i : i + 30, times + 50, :10]
                ).max(2)
            )
            if k in ("C", "CD"):
                trace[k].append(z["trace" + k])
    p = {k: np.concatenate(v) for k, v in p.items()}
    d = {k: np.concatenate(v) for k, v in d.items()}
    np.savez(R / "panel.npz", **p)
    np.savez(R / "drift.npz", **d)
    vis = np.concatenate(seen)
    start = ~vis[:, 0].all(1)
    assert start.sum() >= 200 and start[wipe].all()
    groups = dict(
        initial=start,
        clear=~start,
        crossing=norm(truth[:, :, 0] - truth[:, :, 1]).min(1) < 4,
        gap=failure((~vis).transpose(0, 2, 1).reshape(-1, 201)).reshape(-1, 2).max(1)
        >= 25,
        reentry=(vis[:, 1:] & ~vis[:, :-1]).any((1, 2)),
        rotation=G["call"] == 3,
    )
    cam = {}
    for k, r in d.items():
        delays = []
        for i, err in enumerate(r):
            j = int(np.ceil((5 + streams[1][i] % 7) * 25 / 2))
            t = np.where(err[j:] <= 1)[0]
            delays.append(t[0] if len(t) else 201)
        a = np.array(delays)
        cam[k] = dict(
            p95=np.percentile(r, 95),
            duration=np.percentile(failure(r > 3), [50, 95]) / 25,
            censored=(a == 201).sum(),
            delay=np.percentile(a[a < 201], [50, 95]) / 25,
            steps=np.concatenate(trace[k]).mean(0) if k in trace else [],
        )
    write("camera", cam)
    H = np.concatenate(banks, 1).astype(float)
    wt = np.array([0.42, 0.24, 0.14, 0.10, 0.10])
    dist = lambda v: np.sqrt(((v * v).sum(-1)).mean((-1, -2)))
    diversity = sum(
        wt[i] * wt[j] * dist(H[i] - H[j]) for i in range(5) for j in range(5)
    )
    energy = wt @ dist(H - truth) - 0.5 * diversity
    success = (norm(H - truth) <= 5).all((2, 3)).any(0)
    hit = (norm(p["CDEF"] - truth) <= 5).all((1, 2))
    prob = wt @ (norm(H - p["CDEF"]) <= 5).all((2, 3))
    ece = (
        sum(
            abs((prob - hit)[np.minimum(9, (prob * 10).astype(int)) == j].sum())
            for j in range(10)
        )
        / 1200
    )
    radius = np.concatenate(scales) * np.sqrt(-2 * np.log(0.1))
    write(
        "audit",
        dict(
            diversity=diversity.mean(),
            energy=energy.mean(),
            oracle=success.sum(),
            oracle_only=(success & ~hit).sum(),
            mean_only=(~success & hit).sum(),
            ece=ece,
            brier=np.mean((prob - hit) ** 2),
            radius=radius.mean(),
            coverage=(norm(p["CDEF"] - truth) <= radius).mean(),
            groups={k: v.sum() for k, v in groups.items()},
        ),
    )
    index = np.random.default_rng(41).integers(0, 1200, (5000, 1200), dtype="i")
    out = {}
    for tag in arms:
        a = p[tag]
        e = norm(a - truth)
        v, draw = estimate(e, d[lens(tag)] > 3, index)
        win = (e <= 5).all((1, 2))
        if tag == "Q":
            base = v
            baseline = draw
            control = win
        near = norm(a[:, :, :, None] - y[:, :, None, :10])
        near = np.where(ids[:, None, :, None] // 5 == np.arange(10) // 5, near, np.inf)
        valid = near.min(3) <= 5
        switches = (
            (np.diff(near.argmin(3), axis=1) != 0) & valid[:, 1:] & valid[:, :-1]
        ).sum()
        first = np.bincount((e > 5).any(-1).argmax(1)[~win] // 5, minlength=8)
        out[tag] = dict(
            whole=v[0],
            drift=v[1],
            tail=v[2],
            named=v[3],
            rmse=v[4],
            success=win.sum(),
            repair=(win & ~control).sum(),
            damage=(control & ~win).sum(),
            switches=switches,
            first=first,
            groups={k: 100 * win[g].mean() for k, g in groups.items() if g.any()},
            ci=interval(draw),
            delta_ci=interval(draw - baseline),
            adjusted=np.percentile(draw, [2.5 / 3, 100 - 2.5 / 3], axis=0),
            adjusted_delta=np.percentile(
                draw - baseline, [2.5 / 3, 100 - 2.5 / 3], axis=0
            ),
            change=v - base,
            relative=1 - v / base,
            met=bool(v[0] > 40 and v[1] < 5 and v[2] < 20),
        )
        print(tag, v, flush=True)
    write("results", out)
