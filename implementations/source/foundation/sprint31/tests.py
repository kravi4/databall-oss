from sweep import *

z = np.load(Q / "out0.npz")
h = z["camera"][:4]
a = read(Q, 0)[:4]
o, m = predict(a, {k: h for k in ["Q", "D", "C", "CD"]})
assert np.array_equal(o["Q"], z["ABCDE"][:4])
assert np.array_equal(o["E"], o["CDE"])
assert np.array_equal(o["F"], o["CDF"])
r = old.observations(a, None, h, True)
v, w = memory(r, h)
assert np.isfinite(v).all(-1).sum() > 100
for j in range(10):
    for k in range(j):
        assert not (v[:, :, j] == v[:, :, k]).all(-1).any()
b = r.copy()
b[:, 90:110, :, 3:8] = b[:, 90:110, :, 3:8][..., ::-1]
b[:, 10:45] = np.nan
q = h.copy()
q[:, 80:, 2] += 1
x, y = memory(b, q)
assert (y[:, 10:45] == 0).all() and np.isfinite(y).all()
print(
    "four Q replay controls, identical-camera controls, uniqueness, corruption and missing spans pass"
)
for k in ("1205", "1206", "1210"):
    f = dict(np.load(R / f"dev{k}.npz"))
    p, hist = bundle(f, True)
    e = norm(geo.project(p[None], f["uv"][None])[0] - f["X"])
    assert np.median(e) < 0.8 and np.isfinite(hist).all()
print("development bundle passes")
