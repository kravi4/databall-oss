"""Read saved scores only. Never run target inference here."""

from pathlib import Path
import os, numpy as np, json, hashlib

U = Path(os.environ["U"])


def audit(rows):
    a = rows.mean(0, dtype=float)
    a[0] **= 0.5
    return a


out = {}
for name in ["original", "follow", "hard", "transfer", "zone", "C"]:
    y = json.loads(Path("evidence/" + name + ".json").read_text())
    rows = np.load(U / (name + "rows.npz"))
    with np.load(U / ("vis" + name + ".npz")) as v:
        assert np.isnan(v["obs"]).sum() == 160
        for k, tag in [("old", "prior"), ("new", "ABCDEF")]:
            d = np.linalg.norm(v[k] - v["x"], axis=-1).max(2)
            assert np.allclose((d**2).mean(1), rows[tag][v["indices"], 0], atol=1e-4)
    for k in rows.files:
        assert rows[k].shape == (y["n"], 7)
        assert np.allclose(audit(rows[k]), y["metrics"][k])
        assert ((rows[k][:, 4] == 1) == (rows[k][:, 6] == 40)).all()
    assert y["strictCount"] == int(rows["ABCDEF"][:, 4].sum())
    assert np.array_equal(rows["C"], rows["E"])
    p = rows["ABCDEF"]
    rng = np.random.default_rng(98)
    scores = []
    for _ in range(100):
        s = p[rng.integers(len(p), size=(100, len(p)))].mean(1)
        scores.extend(np.stack([np.sqrt(s[:, 0]), s[:, 4]], 1))
    out[name] = dict(
        arms=len(rows.files),
        absolute95=np.quantile(scores, [0.025, 0.975], axis=0).tolist(),
        success=y["strictCount"],
    )
print(out)
Path("evidence/check.json").write_text(json.dumps(out, indent=2))
