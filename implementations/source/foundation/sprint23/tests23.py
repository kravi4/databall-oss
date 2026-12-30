from infer23 import *

ms = models()
z = load(O / "J.npz")
s = z["ids"][:1000, :2]
x = z["x"][:1000]
y = mask(x, s)
b = z["pre"][:1000]
h = z["hist"][:1000]
r = np.arange(len(s))
rng = np.random.default_rng(41)
idx = np.c_[
    rng.random((1000, 5)).argsort(1),
    5 + rng.random((1000, 5)).argsort(1),
    np.full(1000, 10),
]
inv = np.take_along_axis(idx.argsort(1), s, 1)


def go(y, s, b, h, lag=39):
    st = base(y, s, b, lag=lag, branch=False)
    dy = base(y, s, b, lag=lag)
    if lag < 39:
        a, u = signals(ms[0], y, s, st)
        return combine(st, dy, a, u, s, history(y, s, b, h))
    return infer(ms, y, s, b, h, st, dy)[0]["full"]


p = go(y, s, b, h)
q = go(
    take(y, idx),
    inv,
    take(b, idx),
    np.stack([take(v, idx) for v in h.transpose(1, 0, 2, 3, 4)], 1),
)
drift = norm(p - q).max()
print("drift", drift, flush=True)
assert drift < 0.001
for lag in [0, 5]:
    a = y[:24].copy()
    a[:, 28:] += 10
    f = lambda v: go(v, s[:24], b[:24], h[:24], lag)
    assert np.array_equal(f(y[:24])[:, : 28 - lag], f(a)[:, : 28 - lag])
assert np.array_equal(y, mask(x + 100 * (y == 0), s))
assert np.allclose(memories(h[:12], s[:12]), memories(h[:12, ::-1], s[:12]), atol=1e-5)
rows = np.load(O / "rows.npz")
truth = take(x, s)
c = z["call"][:1000]
out = dict(
    drift=drift,
    count=1000,
    derivatives=True,
    prefix=[0, 5],
    J=score(p[950:], truth[950:], c[950:])[1],
)
for k in ["1full", "2full", "2static"]:
    out[k] = rows[k].mean(0).tolist()
assert rows["2full"][z["call"] == 3, 2].sum() == 0
save("audit", out)
