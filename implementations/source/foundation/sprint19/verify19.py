from model19 import *

x, j, *_ = fixture(1000, 611)
y = observed(x, j, 0)[0]
p = estimate(y, j, ["all"])["all"]
z, jj = reorder(x, j, 76541)
pred = estimate(observed(z, jj, 0)[0], jj, ["all"])["all"]
drift = dist(pred - p)
assert drift.max() < 0.001, drift.max()
xx = x.clone()
xx[t.arange(len(x)), :, j] = 108
assert t.equal(observed(xx, j, 0)[0], y)
flip = t.tensor([94.0, 50.0])
r = estimate(observed(flip - x, j, 0)[0], j, ["all"])["all"]
ref = dist(flip - p - r).max()
assert ref < 0.001, ref
out = dict(count=len(j), maximum=drift.max(), mean=drift.mean(), reflection=ref)
x, j, *_ = fixture(300, 189)
perm = t.tensor([2, 3, 4, 0, 1, 5, 6, 7, 8, 9, 10])
for label, xx, jj in [
    ("ordered", x, j),
    ("permuted", x[:, :, perm], perm.argsort()[j]),
]:
    y = observed(xx, jj, 0)[0]
    old = ensemble(*features(y, jj), "adaptive")[0]
    out[label] = agg(score(old, xx, jj)[None])
    out[label + "19"] = agg(score(estimate(y, jj, ["all"])["all"], xx, jj)[None])
    assert abs(out[label][0] - (10.249 if label == "ordered" else 17.568)) < 0.00051
with np.load(K / "Frows.npz") as f:
    for k, v, w in [("prior", 4.099, 31.33), ("BCDEF", 4.381, 28.42)]:
        a = agg(f[k][None])
        assert abs(a[0] - v) < 0.00051 and abs(a[4] * 100 - w) < 0.0051
        out[k] = a
save("audit", out)
print(out)
