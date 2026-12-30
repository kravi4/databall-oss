from factor import *
import json, math, hashlib, itertools, csv

ev = Path("evidence")


def save(name, x):
    (ev / (name + ".json")).write_text(
        json.dumps(x, indent=1, default=lambda o: o.tolist(), allow_nan=False)
    )


files = [R / f"part{i}.npz" for i in range(0, 1200, 100)]
lock = ev / "predictions.sha256"
digest = "".join(
    hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n" for f in files
)
if not lock.exists():
    lock.write_text(digest)
assert lock.read_text() == digest
parts = [np.load(f) for f in files]
p = np.concatenate([a["p"] for a in parts], 2)
z = np.load(O / "groups.npz")
s = z["ids"][:, :2]
rot = z["call"] == 3
truth = pair(np.load(O / "O.npy", mmap_mode="r")[:, 50:][:, grid], s)
assert truth.shape == (1200, 40, 2, 2)
m = np.ones((1200, 40), bool)


def best(a, frame=False):
    d = ((a - truth) ** 2).sum(-1)
    axes = -1 if frame else (-2, -1)
    j = np.lexsort((d.sum(axes), (d > 25).sum(axes)), axis=0)[0]
    return a[(j, *np.indices(j.shape))]


g = np.stack([best(x) for x in p])
rng = np.random.default_rng(41)
W = rng.multinomial(1200, np.full(1200, 1 / 1200), 5000) / 12
letters = "ABCDEFG"


def tag(k):
    return "".join(c for i, c in enumerate(letters) if k >> i & 1) or "base"


def metrics(a):
    r = rows(a, truth, m)
    e = np.linalg.norm(a - truth, axis=-1)
    return dict(
        zip(["whole", "named", "rmse", "rotation", "idf"], stats(r, rot)),
        n=int(r[:, 2].sum()),
        p95=np.percentile(e, 95),
        tail=np.sort(e.max((1, 2)))[-120:].mean(),
        ade=e.mean(),
        fde=e[:, -1].mean(),
    )


res = {}
for b in range(2):
    pred = np.concatenate([p[:, b], g])
    err = ((pred - truth) ** 2).sum(-1)
    v = (err <= 25).all((2, 3)).astype(int)
    hist = np.load(O / "rows.npz")[bank[b]]
    assert np.array_equal(v[0], hist[:, 2]) and (err[0] <= 25).sum() == hist[:, 1].sum()
    assert np.array_equal(
        v[64:], ((p - truth) ** 2).sum(-1).__le__(25).all((3, 4)).any(1)
    )
    delta = v - v[0]

    def interval(arr):
        a = W @ arr.T
        return np.percentile(a, [2.5, 97.5, 2.5 / 7, 100 - 2.5 / 7], axis=0).T

    ci = interval(delta)
    named = (err <= 25).mean((2, 3))
    hits_ci = interval(named - named[0])
    rm = np.sqrt((W / 100) @ err.mean((2, 3)).T)
    rm_ci = np.percentile(rm - rm[:, :1], [2.5, 97.5], axis=0).T
    phi = np.stack(
        [
            sum(
                (v[k | i] - v[k]) / (7 * math.comb(6, k.bit_count()))
                for k in range(128)
                if not k & i
            )
            for i in [1, 2, 4, 8, 16, 32, 64]
        ]
    )
    assert np.allclose(phi.sum(0), delta[-1])
    arms = {}
    for k, a in enumerate(pred):
        q = metrics(a)
        first = np.argmax((err[k] > 25).any(2), 1)
        arms[tag(k)] = dict(
            q,
            delta=delta[k].sum() / 12,
            ci=ci[k],
            named_delta_ci=hits_ci[k],
            rmse_delta_ci=rm_ci[k],
            fix=(delta[k] > 0).sum(),
            hurt=(delta[k] < 0).sum(),
            first=np.bincount(first[v[k] == 0] // 5, minlength=8),
        )
    pairs = {
        tag(i + j): ((delta[i + j] - delta[i] - delta[j]).sum() / 12)
        for i, j in itertools.combinations([1, 2, 4, 8, 16, 32, 64], 2)
    }
    res[bank[b]] = dict(
        arms=arms, shapley=phi.sum(1) / 12, interval=interval(phi), interactions=pairs
    )
    print(
        bank[b],
        [
            (k, a["n"], a["fix"], a["hurt"], round(a["rmse"], 3))
            for k, a in arms.items()
            if len(k) == 1 or k in ["base", "ABCDEFG"]
        ],
        phi.sum(1) / 12,
        flush=True,
    )
    if b:
        continue
    fail = v[0] == 0
    assert fail.sum() == 526
    singles = v[[1, 2, 4, 8, 16, 32, 64]].T
    t0 = np.argmax((err[0] > 25).any(2), 1)
    histo = np.stack([singles[fail & (t0 // 5 == i)].sum(0) for i in range(8)])
    np.save(R / "complete.npy", pred[-1])
    vis = np.take_along_axis(
        np.concatenate([a["state"] for a in parts]), s[:, None, :], axis=2
    )
    audit = []
    for i in np.where(fail)[0]:
        j = t0[i]
        l = err[0, i, j].argmax()
        audit.append(
            [
                i,
                grid[j] / 50,
                s[i, l],
                np.sqrt(err[0, i, j, l]),
                vis[i, grid[j] // 2, l],
                "".join(np.array(list(letters))[singles[i] > 0]),
                v[-1, i],
                v[:, i].sum(),
                int(rot[i]),
            ]
        )
    with open(R / "audit.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            "roster seconds player error previous_visibility rescues full successes rotation".split()
        )
        w.writerows(audit)
    gaps = [[] for _ in range(4)]
    open_end = 0
    for i, l in np.ndindex(1200, 2):
        starts = np.diff(np.r_[0, (vis[i, :, l] != 2).astype(int), 0])
        for a, c in zip(*[np.where(starts == u)[0] for u in (1, -1)]):
            if c == 201:
                open_end += 1
                continue
            mask = (grid >= query[a]) & (grid < query[c])
            gaps[np.searchsorted([0.2, 0.5, 1.0], (c - a) / 25)].append(
                err[[0, 32], i, :, l][:, mask]
            )
    summary = []
    for arr in gaps:
        e = np.concatenate(arr, 1) if arr else np.empty((2, 0))
        summary.append(
            dict(
                events=len(arr),
                points=e.shape[1],
                rmse=np.sqrt(e.mean(1)) if e.size else None,
                hits=(e <= 25).sum(1),
            )
        )
    save(
        "failure",
        dict(
            n=len(audit),
            counts=np.bincount(singles[fail].sum(1), minlength=8),
            rescue=histo,
            none=(v.sum(0) == 0).sum(),
            residual=(1 - v[-1]).sum(),
            matched=sum(q["matched"] for q in parts),
            total=sum(q["total"] for q in parts),
            previous=np.bincount([x[4] for x in audit], minlength=3),
            gaps=summary,
            censored=open_end,
        ),
    )
pool = np.stack([np.load(O / (k + ".npy")) for k in bank])
assert np.isfinite(pool).all()
res["selection"] = {
    str(n) + k: metrics(best(pool[:n], k == "frame"))
    for n in [2, len(pool)]
    for k in ["whole", "frame"]
}
print(res["selection"])
save("results", res)
