"""Read saved scores only. Never run target inference here."""

from pathlib import Path
import os, numpy as np, json, hashlib

U = Path(os.environ["N"])


def audit(rows):
    a = rows.mean(0, dtype=float)
    a[0] **= 0.5
    return a


out = {}
for name in ["original", "follow", "hard", "transfer", "zone", "I"]:
    y = json.loads(Path("evidence/" + name + ".json").read_text())
    rows = np.load(U / (name + "rows.npz"))
    with np.load(U / ("vis" + name + ".npz")) as v:
        assert np.isnan(v["obs"]).sum() == 160
        for k, tag in [("old", "xx"), ("new", "all")]:
            d = np.linalg.norm(v[k] - v["x"], axis=-1).max(2)
            assert np.allclose((d**2).mean(1), rows[tag][v["indices"], 0], atol=1e-4)
    for k in rows.files:
        assert rows[k].shape == (y["n"], 7)
        assert np.allclose(audit(rows[k]), y["metrics"][k])
        assert ((rows[k][:, 4] == 1) == (rows[k][:, 6] == 40)).all()
    assert y["strict"] == int(rows["all"][:, 4].sum())
    p = rows["all"]
    rng = np.random.default_rng(98)
    scores = []
    for _ in range(100):
        s = p[rng.integers(len(p), size=(100, len(p)))].mean(1)
        scores.extend(np.stack([np.sqrt(s[:, 0]), s[:, 4]], 1))
    out[name] = dict(
        arms=len(rows.files),
        absolute95=np.quantile(scores, [0.025, 0.975], axis=0).tolist(),
        success=y["strict"],
    )
print(out)
Path("evidence/check.json").write_text(json.dumps(out, indent=2))
a = np.load(U / "Irows.npz")
idx = np.argsort(a["prior"][:, 0])[-120:]


def tail(v):
    return np.sqrt(np.partition(v, -120, axis=-1)[..., -120:].mean(-1))


def line(v):
    q = v[:, 0]
    return [
        float(tail(q)),
        float(np.sqrt(q[idx].mean())),
        *np.quantile(np.sqrt(q), [0.1, 0.5, 0.9, 0.95, 0.99]).tolist(),
    ]


d = {k: line(a[k]) for k in a.files}
rng = np.random.default_rng(18)
ints = {}
for k in ["prior", "old", "xx"]:
    sims = []
    for i in range(100):
        ids = rng.integers(1200, size=(100, 1200))
        v = a["all"][ids]
        u = a[k][ids]
        sims.append(
            np.stack(
                [
                    np.sqrt(v[:, :, 0].mean(1)) - np.sqrt(u[:, :, 0].mean(1)),
                    (v[:, :, 4] - u[:, :, 4]).mean(1),
                    1 - tail(v[:, :, 0]) / tail(u[:, :, 0]),
                ],
                1,
            )
        )
    ints[k] = np.quantile(np.concatenate(sims), [0.025, 0.975], axis=0).tolist()
Path("evidence/tail.json").write_text(json.dumps(dict(values=d, intervals=ints)))
g = np.load(U / "I.npz")
j = g["j"]
x = g["x"]
pred = np.load(U / "Ipred.npz")
for key in pred.files:
    err = np.linalg.norm(pred[key] - x[np.arange(len(j)), :, j], axis=-1)
    assert np.allclose((err**2).mean(1), a[key][:, 0], atol=0.0001)
    assert np.array_equal(err.max(1) <= 5, a[key][:, 4])
assert len(np.unique(g["roster"])) == 12000
d = {}
for k in range(1, 6):
    tr = x[np.arange(120)[:, None], :, g["ids"][:120, :k]].transpose(0, 2, 1, 3)
    for tag in [
        "cold",
        "pre",
        "support",
        "both",
        "shuffled",
        "swap",
        "heuristic",
        "XX",
    ]:
        name = f"{k}-{tag}"
        z = np.load(U / f"paths{name}.npz")
        e = np.linalg.norm(z["paths"] - tr[:, None], axis=-1)
        assert np.allclose((e <= 5).mean((2, 3)), z["hits"])
        assert np.isclose(z["hits"][:, 0].mean(), y["joint"][name]["named"])
        if k == 2:
            d[tag] = z["hits"][:, 0]
s = rng.integers(120, size=(10000, 120))
ci = lambda v: np.quantile(v[s].mean(1), [0.025, 0.975]).tolist()
res = dict(
    pre=ci(d["pre"]),
    diff={k: ci(d["pre"] - v) for k, v in d.items()},
    counts={k: int(a[k][:, 4].sum()) for k in ["prior", "old", "xx", "all"]},
)
Path("evidence/named.json").write_text(json.dumps(res))
