import numpy as np, os, json
from pathlib import Path

m = Path(os.environ["M"])
h = np.load(m / "H.npz")
a = np.load(m / "Hrows.npz")
x = h["x"]
j = h["j"]
p = np.load(m / "Hpred.npz")
for k in p.files:
    d = np.linalg.norm(p[k] - x[np.arange(len(j)), :, j], axis=-1)
    assert np.allclose((d * d).mean(1), a[k][:, 0], atol=0.0001)
    assert np.array_equal(d.max(1) <= 5, a[k][:, 4])
prob = np.load(m / "latent.npz")["prob"]
e = h["edge"]
assert np.allclose(prob.sum(3), 1)
assert np.all(np.bincount(h["call"])[1:] == 300)
hidden = (np.arange(5) == j[:, None, None] - 5) | (
    (e == j[:, None, None]) & (j[:, None, None] < 5)
)
correct = prob.argmax(3) == e
out = dict(
    hiddenAccuracy=float(correct[hidden].mean()),
    visibleAccuracy=float(correct[~hidden].mean()),
    counts={k: int(a[k][:, 4].sum()) for k in ["prior", "old", "all"]},
)
for gap in [0, 1]:
    v = np.load(m / f"joint2-{gap}.npz")["paths"][:, 0]
    true = x[np.arange(120)[:, None], :, h["ids"][:120, :2]].transpose(0, 2, 1, 3)
    if gap:
        true = true[:, 8:32]
    hits = np.linalg.norm(v - true, axis=-1) <= 5
    swaps = np.linalg.norm(v - true[:, :, ::-1], axis=-1) <= 5
    out[str(gap)] = dict(
        named=float(hits.mean()),
        bestFixed=float(np.maximum(hits.mean((1, 2)), swaps.mean((1, 2))).mean()),
    )
print(out)
Path("evidence/post.json").write_text(json.dumps(out))
