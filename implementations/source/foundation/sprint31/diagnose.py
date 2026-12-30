"""Descriptive checks prewritten before R outcomes. No selection or refitting."""

from arena import *

g = np.load(R / "groups.npz")
p = np.load(R / "panel.npz")
y = np.take_along_axis(
    np.load(R / "R.npy", mmap_mode="r")[:, grid + 50], g["ids"][:, None, :, None], 2
)


def stats(v):
    e = np.linalg.norm(v - y, axis=-1)
    m = e.max((1, 2))
    return m, e


center, e = stats(np.array([70.5, 25]))
out = {
    "fixed_center": [
        float((center <= 5).mean() * 100),
        float((e <= 5).mean() * 100),
        float(np.sqrt((e**2).mean())),
        float(np.sort(center)[-120:].mean()),
    ]
}
drift = np.load(R / "drift.npz")["CD"]
severe = (drift > 3).mean(1) > 0.1
res = {k: stats(p[k])[0] for k in p.files}
a = res["CDEF"]
for k, b in res.items():
    out[k] = {
        "severe20": int((b > 20).sum()),
        "fixed": int(((a <= 5) & (b > 5)).sum()),
        "lost": int(((a > 5) & (b <= 5)).sum()),
        "less_tail": int(((a <= 20) & (b > 20)).sum()),
        "new_tail": int(((a > 20) & (b <= 20)).sum()),
    }
out["drift_groups"] = [
    [int(z.sum()), int((a[z] <= 5).sum()), int((a[z] > 20).sum())]
    for z in (severe, ~severe)
]
# independent verification of encoded factorial contrasts via successive differencing
f = json.load(open("evidence/factor.json"))
cube = np.array([f["cells"][format(i, "03b")] for i in range(8)]).reshape(2, 2, 2, 6)
for k, v in f["effects"].items():
    q = cube
    for bit in k:
        q = q[1] - q[0] if bit == "1" else q.mean(0)
    np.testing.assert_allclose(q, v, atol=1e-6)
Path("evidence/diagnosis.json").write_text(json.dumps(out, indent=2))
print("factorial contrasts reconcile and saved panels have", len(p.files), "arms")
