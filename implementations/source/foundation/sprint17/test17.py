from forecast17 import *

cost = t.rand(12, 5, 5, requires_grad=True)
mat = sink(cost)
mat.square().sum().backward()
assert t.isfinite(cost.grad).all() and cost.grad.abs().sum() > 0
assert max(float((mat.detach().sum(i) - 1).abs().max()) for i in [1, 2]) < 1e-5
x, j, G, a, b, c, v = source17(1702)
y = observed(x, j, 0)[0]
preds, paths, out, p = infer(y, j)
alt, _, o2, _ = infer(observed(v, j, 0)[0], j)
z = x.clone()
z[t.arange(len(j)), :, j] = 900
assert t.equal(observed(z, j, 0)[0], y)
perm = t.tensor([2, 1, 3, 4, 0, 6, 7, 9, 8, 5, 10])
pp = infer(y[:32, :, perm], perm.argsort()[j[:32]])[0]
drift = (pp[full] - preds[full][:32]).abs().max()
assert drift < 0.002, drift
audit = {}
with np.load(V / "Drows.npz") as rows:
    for k, d, h in [
        ("prior", 4.586, 20.5),
        ("BCDEF", 4.452, 20.5),
        ("random", 4.409, 19.92),
        ("signature", 4.414, 25.08),
    ]:
        m = agg(rows[k][None])
        assert abs(m[0] - d) < 0.0006 and abs(m[4] * 100 - h) < 0.006
        audit[k] = m
audit.update(
    tactics=tactical(out, a, b, c),
    drift=drift,
    game=(out[0].argmax(1) == G).float().mean(),
    invariant=(out[0].argmax(1) == o2[0].argmax(1)).float().mean(),
    reaction=(x[:, :, 5:10] - v[:, :, 5:10]).norm(dim=-1).mean(),
    effect={
        k: ((alt[k] - preds[k]) - (at(v, j) - at(x, j))).norm(dim=-1).mean()
        for k in ["C", "F", full]
    },
    null=(at(v, j) - at(x, j)).norm(dim=-1).mean(),
    radius=(preds[full] - at(x, j)).norm(dim=-1).amax(1).quantile(0.90),
    metrics={k: agg(score(q, x, j)[None]) for k, q in preds.items()},
)
save("audit", audit)
print("sinkhorn, gradient, invariance, mask, replay and controls OK")
