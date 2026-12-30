from route20 import *

with np.load(L / "Grows.npz") as f:
    a = agg(f["all"][None])
    assert abs(a[0] - 4.077) < 0.00051 and abs(a[4] - 0.5367) < 0.00005
unit = t.eye(6)[None, None, :5]
assert t.equal(bound(unit), unit)
z = t.zeros_like(unit)
z[..., 0] = 1
assert abs(float(bound(z).sum()) - 1.35) < 1e-5
x, j, *_ = fixture(1000, 6312)
y = observed(x, j, 0)[0]
z = x.clone()
z[t.arange(1000), :, j] = 101
assert t.equal(y, observed(z, j, 0)[0])


def pred(y, j):
    return predict(y, j, *controls(y, j))[0]


p = pred(y, j)
v = y[:40].clone()
v[:, 21:] += 10
for lag, key in [(0, "causal"), (5, "lag")]:
    b = reconstruct(v, j[:40], *classify(v, j[:40], lag), lag)
    assert t.allclose(b[:, : 21 - lag], p[key][:40, : 21 - lag], atol=1e-4)
x, j = reorder(x, j, 209)
d = dist(p["all"] - pred(observed(x, j, 0)[0], j)["all"])
print(d.max(), flush=True)
assert d.max() < 0.001
save("audit", dict(count=len(j), maximum=d.max(), G=a))
