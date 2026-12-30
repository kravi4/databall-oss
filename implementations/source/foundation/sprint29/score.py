from run import *
from collections import defaultdict

ev = Path("evidence")


def save(name, obj):
    (ev / (name + ".json")).write_text(
        json.dumps(obj, default=lambda z: z.tolist(), indent=1, allow_nan=False)
    )


lock = json.loads((ev / "predictions.json").read_text())
assert len(lock) == 30 and all(sha(R / k) == v for k, v in lock.items())
G = np.load(R / "groups.npz")
ids = G["ids"]
T = np.load(R / "P.npy", mmap_mode="r")
y = T[:, grid + 50]
truth = pair(y, ids)
assert truth.shape == (1200, 40, 2, 2)
p = defaultdict(list)
cam = defaultdict(list)
hist = 0
unseen = []
left = []
cross = []
for i in range(0, 1200, 40):
    z = np.load(R / f"pred{i}.npz")
    g = [dict(np.load(R / f"t{j}.npz")) for j in batch(i)]
    ref, vis, uv = [np.stack([q[k] for q in g]) for k in ["h", "visible", "uv"]]
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in batch(i)])
    o = np.load(R / f"bound{i}.npz")
    s = ids[i : i + 40]
    hist = hist + o["hist"]
    unseen.extend(~np.take_along_axis(vis[:, 0], s, 1).all(1))
    left.append(((uv[:, 0, :, 0] < 0) | (uv[:, 0, :, 0] >= 480)).any(1))
    for tag in ["BC", "hybridBC", "ABCDEFG"]:
        p[tag].append(o[tag])
    for tag in arms:
        p[tag].append(pair(z[tag], s))
    X = T[i : i + 40, ts + 50, :10]
    q = o["winner"]
    gt = np.take_along_axis(X, q.clip(0)[..., None], 2)
    for k in ("hybrid", "A", "B", "AB"):
        h = z["camintegrated" if k=="hybrid" else "cam"+k]
        # camera-only worst court error at four fixed probe locations
        d = np.max(
            abs((h - ref) @ np.array([[55, 90, 55, 90], [-20, 20, 20, -20], [1] * 4])),
            2,
        ) / abs(h[:, :, 0])
        mapped = map_pixels(a, h)
        ft = norm(mapped[..., 11:13] - gt)
        mask = (q >= 0) & np.isfinite(mapped[..., 0])
        onset = np.ceil((5 + np.arange(i, i + 40) % 7) * 25 / 2).astype(int)
        delay = []
        for a0, ix in zip(d, onset):
            t0 = np.where(a0[ix:] <= 1)[0]
            delay.append(t0[0] if len(t0) else 201)
        cam[k].append((d, ft[mask], delay))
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
        delay95=np.percentile(delay[delay < 201], 95) / 25,
        censored=(delay == 201).sum(),
        late=(delay > 5).sum(),
    )
save(
    "camera",
    dict(
        camera=cal,
        confidence_bins=hist,
        ece=abs(hist[1] - hist[2]).sum() / hist[0].sum(),
        unseen=sum(unseen),
        offscreen=np.concatenate(left).sum(),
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


base = metric(p["hybrid"])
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
        rotation=r[rot, 0].mean() * 100,
        missing=r[unseen, 0].mean() * 100,
        met=bool(v[0] > 71 and v[1] > 99 and v[2] < 1.5),
    )
    print(tag, v, flush=True)
    assert out[tag]["success"] == base[:, 0].sum() + w.sum()
save("results", out)
