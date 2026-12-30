from scene import *

s = np.load(R / "groups.npz")["ids"]
p = np.load(R / "panel.npz")
y = np.take_along_axis(
    np.load(R / "S.npy", mmap_mode="r")[:, grid + 50], s[:, None, :, None], 2
)
peak = lambda x: np.linalg.norm(x - y, axis=-1).max((1, 2))
center = peak([70.5, 25])
a = peak(p["BCDEF"])
q = {}
for k in p.files:
    b = peak(p[k])
    q[k] = [
        int((b > 20).sum()),
        int(((a <= 5) & (b > 5)).sum()),
        int(((a > 5) & (b <= 5)).sum()),
        int(((a <= 20) & (b > 20)).sum()),
        int(((a > 20) & (b <= 20)).sum()),
    ]
q["center"] = [float((center <= 5).mean()), float(np.sort(center)[-120:].mean())]
Path("evidence/comparisons.json").write_text(json.dumps(q, indent=1))
print("extreme counts and paired changes", len(p.files))
