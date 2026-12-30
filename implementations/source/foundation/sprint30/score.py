from bounds import *
from collections import defaultdict

ev = Path("evidence")


def save(name, obj):
    (ev / (name + ".json")).write_text(
        json.dumps(obj, default=lambda z: z.tolist(), indent=1, allow_nan=False)
    )


lock = json.loads((ev / "predictions.json").read_text())
assert len(lock) == 40 and all(sha(R / k) == v for k, v in lock.items())
G = np.load(R / "groups.npz")
ids = G["ids"]
T = np.load(R / "Q.npy", mmap_mode="r")
y = T[:, grid + 50]
truth = pair(y, ids)
assert truth.shape == (1200, 40, 2, 2)
p = defaultdict(list)
cam = defaultdict(list)
hist = 0
unseen = []
left = []
cross = []
hy = []
scale = []
observed = []
num = np.zeros(3)
gaps = []
for i in range(0, 1200, 30):
    z = np.load(R / f"out{i}.npz")
    o = np.load(R / f"control{i}.npz")
    g = [dict(np.load(R / f"t{j}.npz")) for j in range(i, i + 30)]
    vis, uv = [np.stack([x[k] for x in g]) for k in ("visible", "uv")]
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in range(i, i + 30)])
    s = ids[i : i + 30]
    seen = np.take_along_axis(vis, s[:, None, :], 2)
    unseen.extend(~seen[:, 0].all(1))
    ticks = np.arange(201)[None, :, None]
    gaps.extend(
        (ticks - np.maximum.accumulate(np.where(seen, ticks, -1), 1)).max((1, 2)) >= 25
    )
    observed.extend((seen[:, 1:] & ~seen[:, :-1]).any((1, 2)))
    for k in ["BC", "hybridBC", "ABCDEFG"]:
        p["oracle" + k].append(o[k])
    for k in [*arms, *["L" + str(l) for l in lags], "PABCDE", "PABCDEF"]:
        p[k].append(pair(z[k], s))
    hy.append(np.stack([pair(b, s) for b in z["hyp"]]))
    scale.append(np.take_along_axis(z["width"], s[:, None, :], 2))
    X = T[i : i + 30, times + 50, :10]
    q = o["match"]
    gt = np.take_along_axis(X, q.clip(0)[..., None], 2)
    h = z["camera"]
    d = norm(project(h, uv) - X).max(2)
    mapped = project(h, a[..., 1:3])
    ft = norm(mapped - gt)
    ix = np.nan_to_num(
        norm(z["nodes"][:, :, :, None] - mapped[:, :, None]), nan=999
    ).argmin(-1)
    m = np.take_along_axis(q, ix, 2)
    valid = np.isfinite(z["nodes"][..., 0])
    num += [((m == slots) & valid).sum(), ((m >= 0) & valid).sum(), valid.sum()]
    delay = []
    for row, j in zip(d, np.ceil((5 + np.arange(i, i + 30) % 7) * 25 / 2).astype(int)):
        t0 = np.where(row[j:] <= 1)[0]
        delay.append(t0[0] if len(t0) else 201)
    cam["Q"].append((d, ft[q >= 0], delay))
assert sum(unseen) >= 200
cal = {}
for k, items in cam.items():
    d, ft, delay = map(np.concatenate, zip(*items))
    cal[k] = dict(
        p50=np.nanmedian(d),
        p95=np.nanpercentile(d, 95),
        lost=(~np.isfinite(d)).mean(),
        catastrophic=(~(d <= 3)).mean(),
        foot_rmse=np.sqrt((ft**2).mean()),
        accepted=len(ft),
        delay95=(
            np.percentile(delay[delay < 201], 95) / 25 if (delay < 201).any() else None
        ),
        censored=(delay == 201).sum(),
        late=(delay > 5).sum(),
    )
H = np.concatenate(hy, 1).astype(float)
mean = np.concatenate(p["ABCDE"])
w = np.array([0.45, 0.25, 0.15, 0.15])
dist = lambda x: np.sqrt(((x * x).sum(-1)).mean((-1, -2)))
spread = sum(w[i] * w[j] * dist(H[i] - H[j]) for i in range(4) for j in range(4))
energy = w @ dist(H - truth) - spread / 2
win = (norm(H - truth) <= 5).all((2, 3)).any(0)
hit = (norm(mean - truth) <= 5).all((1, 2))
prob = w @ (norm(H - mean) <= 5).all((2, 3))
ece = (
    sum(
        abs((prob - hit)[np.minimum(9, (prob * 10).astype(int)) == j].sum())
        for j in range(10)
    )
    / 1200
)
r = np.concatenate(scale) * np.sqrt(-2 * np.log(0.1))
groups = dict(
    start=np.array(unseen),
    clear=~np.array(unseen),
    gap=np.array(gaps),
    reentry=np.array(observed),
    crossing=norm(truth[:, :, 0] - truth[:, :, 1]).min(1) < 4,
    rotation=G["call"] == 3,
)
save(
    "audit",
    dict(
        camera=cal,
        association=num,
        accuracy=num[0] / num[1],
        diversity=spread.mean(),
        energy=energy.mean(),
        radius=r.mean(),
        coverage=(norm(mean - truth) <= r).mean(),
        ece=ece,
        oracle=win.sum(),
        oracle_only=(win & ~hit).sum(),
        mean_only=(~win & hit).sum(),
        groups={k: v.sum() for k, v in groups.items()},
    ),
)
p = {k: np.concatenate(v) for k, v in p.items()}
np.savez(R / "panel.npz", **p)
W = np.random.default_rng(41).multinomial(1200, np.ones(1200) / 1200, 5000) / 1200


def metric(a):
    e = norm(a - truth)
    return np.stack(
        [(e <= 5).all((1, 2)), (e <= 5).mean((1, 2)), (e**2).mean((1, 2))], 1
    )


def transform(m):
    return np.stack([m[..., 0] * 100, m[..., 1] * 100, np.sqrt(m[..., 2])], -1)


base = metric(p["PABCDE"])
baseline = transform(W @ base)
out = {}
for tag, a in p.items():
    r = metric(a)
    e = norm(a - truth)
    boot = transform(W @ r)
    diff = boot - baseline
    v = transform(r.mean(0))
    near = norm(a[:, :, :, None] - y[:, :, None, :10])
    near = np.where(ids[:, None, :, None] // 5 == slots // 5, near, np.inf)
    nearest = near.argmin(3)
    valid = near.min(3) <= 5
    change = (np.diff(nearest, axis=1) != 0) & valid[:, 1:] & valid[:, :-1]
    first = (e > 5).any(-1).argmax(1)
    w = r[:, 0] - base[:, 0]
    rot = G["call"] == 3
    out[tag] = dict(
        whole=v[0],
        named=v[1],
        rmse=v[2],
        success=r[:, 0].sum(),
        ci=np.percentile(boot, [2.5, 97.5], 0),
        delta_ci=np.percentile(diff, [2.5, 97.5], 0),
        simultaneous=np.percentile(boot, [2.5 / 3, 100 - 2.5 / 3], 0),
        gain=w.sum() / 12,
        repair=(w == 1).sum(),
        damage=(w == -1).sum(),
        p95=np.percentile(e, 95),
        tail=np.sort(e.max((1, 2)))[-120:].mean(),
        switches=change.sum(),
        first=np.bincount(first[r[:, 0] == 0] // 5, minlength=8),
        groups={k: r[g, 0].mean() * 100 for k, g in groups.items() if g.any()},
        missing=r[unseen, 0].mean() * 100,
        met=bool(v[0] > 90 and v[1] > 99.5 and v[2] < 0.75),
    )
    print(tag, v, flush=True)
    assert out[tag]["success"] == base[:, 0].sum() + w.sum()
save("results", out)
