import numpy as np, json, os
from pathlib import Path

q = Path(os.environ["Q"])
z = np.load(q / "K.npz")
p = np.load(q / "pred.npz")
r = np.load(q / "rows.npz")
out = {}
summary = json.loads(Path("evidence/results.json").read_text())
for key in p.files:
    x = p[key]
    k = x.shape[2]
    y = z["x"][np.arange(len(x))[:, None], :, z["ids"][:, :k]].transpose(0, 2, 1, 3)
    e = np.linalg.norm(x - y, axis=-1)
    hits = e <= 5
    assert np.array_equal(hits.all((1, 2)), r[key][:, 2])
    assert np.allclose(hits.mean((1, 2)), r[key][:, 1])
    assert abs(np.sqrt(np.mean(e.astype(float) ** 2)) - summary[key]["rmse"]) < 1e-4
    out[key] = dict(
        points=int(hits.sum()),
        tail=np.quantile(e.max((1, 2)), 0.9),
        by=[int(hits[z["call"] == i].all((1, 2)).sum()) for i in range(1, 6)],
    )
out["n"] = [int((z["call"] == i).sum()) for i in range(1, 6)]
assert np.unique(z["roster"]).size == 12000
belief = np.load(q / "belief.npz")
for field in belief.files:
    assert np.allclose(belief[field].sum(-1), 1)
out["double"] = float((belief["link"][..., :5].sum(2) > 1.1).any(-1).mean())
sampling = np.load(q / "sampling.npz")
for model in ["vae", "flow"]:
    for n in [8, 32, 64]:
        a = sampling[model + str(n)]
        assert np.allclose(a.mean(0), summary["samples"][model + str(n)])
        if n > 8:
            assert (a[:, 2] >= sampling[model + str(8 if n == 32 else 32)][:, 2]).all()
    mx = 0
    for i in range(0, 1200, 60):
        t = np.load(q / f"{model}{i}.npy")
        assert (
            t.shape == (60, 64, 40, 2, 2)
            and np.isfinite(t).all()
            and (t >= 0).all()
            and (t <= [94, 50]).all()
        )
        mx = max(mx, float(np.linalg.norm(np.diff(t, axis=2), axis=-1).max()))
    assert mx < 3.14
    out[model] = mx
print("verified", len(p.files), out["full"], out["n"])
Path("evidence/verified.json").write_text(json.dumps(out, indent=2, default=float))
