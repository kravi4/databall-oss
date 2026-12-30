"""Read saved scores only. Never run target inference here."""

from pathlib import Path
import os, numpy as np, json, hashlib

U = Path(os.environ["K"])


def audit(rows):
    a = rows.mean(0, dtype=float)
    a[0] **= 0.5
    return a


out = {}
for name in ["original", "follow", "hard", "transfer", "zone", "F"]:
    y = json.loads(Path("evidence/" + name + ".json").read_text())
    rows = np.load(U / (name + "rows.npz"))
    with np.load(U / ("vis" + name + ".npz")) as v:
        assert np.isnan(v["obs"]).sum() == 160
        for k, tag in [("old", "prior"), ("new", "BCDEF")]:
            d = np.linalg.norm(v[k] - v["x"], axis=-1).max(2)
            assert np.allclose((d**2).mean(1), rows[tag][v["indices"], 0], atol=1e-4)
    for k in rows.files:
        assert rows[k].shape == (y["n"], 7)
        assert np.allclose(audit(rows[k]), y["metrics"][k])
        assert ((rows[k][:, 4] == 1) == (rows[k][:, 6] == 40)).all()
    assert y["strict"] == int(rows["BCDEF"][:, 4].sum())
    p = rows["BCDEF"]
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
a = np.load(U / "Frows.npz")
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
for k in ["prior", "base"]:
    sims = []
    for i in range(100):
        ids = rng.integers(1200, size=(100, 1200))
        v = a["BCDEF"][ids]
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
