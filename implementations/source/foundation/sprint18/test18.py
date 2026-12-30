from filter18 import *

x, j, *_ = fixture(40, 111)
y = observed(x, j, 0)[0]
z = x.clone()
z[t.arange(len(j)), :, j] = 999
assert t.equal(y, observed(z, j, 0)[0])
a, _ = run(y, j, at(y, j))
v = y.clone()
v[:, 21:] += 11
b, _ = run(v, j, at(y, j))
for key, h in [("causal", 21), ("lag", 16), ("adaptive", 21)]:
    assert t.allclose(a[key][:, :h], b[key][:, :h], atol=1e-5)
with np.load(J / "Erows.npz") as data:
    out = {k: agg(data[k][None]) for k in [full, "base"]}
    v = data[full][:, 0]
    out["share"] = float(np.sort(v)[-120:].sum() / v.sum())
    for k, a, b in [(full, 5.149, 37.83), ("base", 5.128, 37.92)]:
        assert abs(out[k][0] - a) < 0.0006 and abs(out[k][4] * 100 - b) < 0.006
    assert abs(out["share"] - 0.4873) < 0.00006
    save("audit", out)
    print(out)
