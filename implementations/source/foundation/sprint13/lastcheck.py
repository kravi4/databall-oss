from controls import *

z = np.load(R / "last.npz")
x, j = t.tensor(z["x"]), t.tensor(z["j"])
a = json.load(open("evidence/ensemble.json"))
for k, v in a.items():
    if k not in ["each", "ci"]:
        assert np.allclose(agg(score(t.tensor(z[k]), x, j)[None]), v)
for i, s in enumerate(seeds):
    for k, v in a["each"][i].items():
        assert np.allclose(agg(score(t.tensor(z[k + str(s)]), x, j)[None]), v)
b = score(t.tensor(z["final"]), x, j)
assert int(b[:, 4].sum()) == 517
rng = np.random.default_rng(431)
res = []
for _ in range(100):
    ix = rng.integers(0, len(x), (100, len(x)))
    res.extend(zip(np.sqrt(b[ix, 0].mean(1)), b[ix, 4].mean(1)))
out = dict(
    ci=np.quantile(res, [0.025, 0.975], axis=0).tolist(),
    affected=int((z["final"] != z["smooth"]).any(2).sum()),
    passes=int(b[:, 4].sum()),
)
print(out)
dump("confirm", out)
idx = [np.where(b[:, 4] == 1)[0][0], np.where(b[:, 4] == 0)[0][0]]
p = x[idx].clone()
p[t.arange(2), :, j[idx]] = t.nan


def pred(k):
    a = p.clone()
    a[t.arange(2), :, j[idx]] = t.tensor(z[k][idx])
    return a


np.savez(R / "viz8", x=x[idx], obs=p, old=pred("temporal"), new=pred("final"))
