"""Post-lock descriptive audit of frozen outputs only."""

from pathlib import Path
import numpy as np, json, os

L = Path(os.environ["L"])
g = np.load(L / "G.npz")
p = np.load(L / "edges.npz")["prob"]
a = np.load(L / "Grows.npz")
pred = np.load(L / "Gpred.npz")
y = g["edge"]
choice = p.argmax(-1)
conf = p.max(-1)
assert np.allclose(p.sum(-1), 1)
bins = []
for k in range(10):
    take = np.minimum((conf * 10).astype(int), 9) == k
    if take.any():
        bins.append(
            [
                int(take.sum()),
                float(conf[take].mean()),
                float((y[take] == choice[take]).mean()),
            ]
        )
mse = a["all"][:, 0]
ids = g["j"]
x = g["x"]
for key in pred.files:
    e = np.linalg.norm(pred[key] - x[np.arange(len(x)), :, ids], axis=-1)
    assert np.allclose((e**2).mean(1), a[key][:, 0], atol=0.0001)
    assert np.array_equal(e.max(1) <= 5, a[key][:, 4])
by = {}
for k in range(1, 6):
    mask = g["call"].max(1) == k
    by[k] = [
        int(mask.sum()),
        float(mse[mask].mean() ** 0.5),
        float(a["all"][mask, 4].mean()),
        float(mse[mask].sum() / mse.sum()),
    ]
out = dict(
    counts={k: int(a[k][:, 4].sum()) for k in ["prior", "old", "all"]},
    types=by,
    bins=bins,
    ece=sum(n * abs(c - r) for n, c, r in bins) / y.size,
    abstain=float((choice == 5).mean()),
    trueNull=float((y == 5).mean()),
    share=float(np.sort(mse)[-120:].sum() / mse.sum()),
)
print(out)
Path("evidence/post.json").write_text(json.dumps(out))
