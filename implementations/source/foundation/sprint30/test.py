from trial import *

p = [dict(np.load(P / f"p{i}.npz")) for i in range(6)]
a, v = [np.stack([q[k] for q in p]) for k in ("a", "v")]
h = np.tile([1.16, 0, 0, 0, 2.62, 0.08, 0, 0, -0.01, 160], (len(a), 201, 1))
p, m = infer(a, v, h)
for ix in [32, 80, 122, 177]:
    b = a.copy()
    w = v.copy()
    f = h.copy()
    b[:, ix:] = np.nan
    w[:, ix:] = np.nan
    f[:, ix:, 9] = 0
    alt = infer(b, w, f, [letters])[0]
    for lag in lags:
        ok = grid + lag / 20 < 2 * ix
        key = "L" + str(lag)
        assert np.array_equal(alt[key][:, ok], p[key][:, ok]), (ix, lag)
for i in range(10):
    for j in range(i):
        assert not ((p["nodes"][:, :, i] == p["nodes"][:, :, j]).all(-1)).any()
print("20 lag/perturbation cells and exclusivity pass")
x = np.tile(np.arange(201)[None, :, None, None], (1, 1, 10, 2)).astype(float) * 0.05 + [
    60,
    20,
]
w = np.ones(x.shape[:3])
x[:, 70:80] = np.nan
w[:, 70:80] = 0
z, bank, width = bridge(x, w, 201, True, True)
assert abs(z[0, 15, 0, 0] - (60 + 0.05 * grid[15] / 2)) < 0.06
print("constant speed recovery passes", m)
