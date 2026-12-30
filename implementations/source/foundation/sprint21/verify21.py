from route21 import *

x, j, _, _, ids, call = data()
with np.load(M / "Hrows.npz") as f:
    a = agg(f["all"][None])
    rotation = float(f["all"][call.numpy() == 3, 4].mean())
    assert (
        abs(a[0] - 3.927) < 0.00051
        and abs(a[4] - 0.4908) < 0.00005
        and abs(rotation - 0.13) < 1e-5
    )
p = t.tensor(np.load(M / "joint2-0.npz")["paths"][:, 0])
truth = gathertracks(x[:120], ids[:120, :2])
named = float((dist(p - truth) <= 5).float().mean())
idf = metrics_id(p, truth)[1]
assert abs(named - 0.5107) < 0.00005 and abs(idf - 0.838) < 0.00005
x, j, *_ = fixture(1000, 6414)
y = observed(x, j, 0)[0]
xp = x.clone()
xp[t.arange(len(j)), :, j] = 200
assert t.equal(y, observed(xp, j, 0)[0])


def pred(y, j):
    return route(y, j, frozen(y, j))[0]["all"]


p = pred(y, j)
xx, jj = reorder(x, j, 6415)
drift = float(dist(p - pred(observed(xx, jj, 0)[0], jj)).max())
print("drift", drift, flush=True)
assert drift < 0.001
checks = {}
for lag in (0, 5, 39):

    def forecast(z):
        return reconstruct(z, j[:32], *state(z, j[:32], lag), 0)

    z = y[:32].clone()
    z[:, 22:] = t.rand_like(z[:, 22:]) * 25
    diff = dist(forecast(y[:32]) - forecast(z))
    checks[str(lag)] = (
        float(diff[:, : 22 - lag].max()) if lag < 22 else float(diff.max())
    )
    if lag < 22:
        assert checks[str(lag)] < 1e-4
assert checks["39"] > 0.001
save(
    "audit",
    dict(
        count=1000,
        maximum=drift,
        H=a,
        rotation=rotation,
        named=named,
        idf=idf,
        prefix=checks,
    ),
)
