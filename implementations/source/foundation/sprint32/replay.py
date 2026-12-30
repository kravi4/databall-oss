from scene import *
from jersey import R31

T = np.load(R31 / "R.npy", mmap_mode="r")
s = np.load(R31 / "groups.npz")["ids"]
t = np.take_along_axis(T[:, grid + 50], s[:, None, :, None], 2)
q = np.load(R31 / "panel.npz")
calc = lambda k: np.linalg.norm(q[k] - t, axis=-1)
e = calc("CDF")
b = calc("CDEF")
x = e.max((1, 2))
y = b.max((1, 2))
drift = (np.load(R31 / "drift.npz")["CD"] > 3).mean() * 100
v = [
    (x <= 5).mean() * 100,
    (e <= 5).mean() * 100,
    np.sqrt((e**2).mean()),
    drift,
    np.sort(x)[-120:].mean(),
]
assert np.allclose(v, [43.17, 90.99, 4.31, 5.28, 30.58], atol=0.005)
a = (x > 5) & (y <= 5)
c = (x <= 5) & (y > 5)
assert a.sum() == 92 and c.sum() == 160
cross = np.linalg.norm(t[:, :, 0] - t[:, :, 1], axis=-1).min(1) < 4
g = np.load(R31 / "drift.npz")["CD"]
out = {"CDF": list(map(float, v))}
for name, m in [("repair", a), ("damage", c)]:
    out[name] = dict(
        total=int(m.sum()),
        crossing=int((m & cross).sum()),
        stable=int((m & (g.max(1) <= 3)).sum()),
        extreme=int((m & (np.maximum(x, y) > 20)).sum()),
        first=int((m & (np.maximum(b, e)[:, 0].max(1) > 5)).sum()),
    )
np.savez(R / "replay", repair=np.where(a)[0], damage=np.where(c)[0])
Path("evidence/replay.json").write_text(json.dumps(out, indent=1))
print(out)
