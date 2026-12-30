from sim26 import *

z = np.load(D / "group.npz")
s = z["ids"]
x = np.load(D / "N.npy", mmap_mode="r")[:, grid]
truth = np.take_along_axis(x, s[:, None, :, None], axis=2)
cross = np.linalg.norm(truth[:, :, 0] - truth[:, :, 1], axis=-1).min(1) < 3
rot = z["call"] == 3
v = np.load(D / "rows.npz")
j = json.load(open("evidence/results.json"))
report = {}
for k in v.files:
    p = np.load(D / (k + "-pred.npy"))
    e = np.linalg.norm(p.astype(float) - truth, axis=-1)
    h = (e <= 5).all((1, 2))
    assert np.array_equal(h, v[k][:, 2])
    assert np.allclose(
        [h.mean(), (e <= 5).mean(), np.mean(e**2) ** 0.5, h[rot].mean()],
        j["arms"][k]["metrics"][:4],
    )
    report[k] = dict(
        cross=int(h[cross].sum()),
        whole=int(h.sum()),
        rotation=int(h[rot].sum()),
        maxError95=float(np.percentile(e.max((1, 2)), 95)),
    )
assert len(v.files) == 21, len(v.files)
print("All independent reductions passed", len(v.files))
Path("evidence/review.json").write_text(json.dumps(report, indent=1))
