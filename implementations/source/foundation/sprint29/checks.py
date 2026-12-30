from run import *
from oracle import compare

x = np.zeros((2, 201, 11, 2), "f")
unique(x, x[:, :, :10], np.zeros((2, 201, 10)))
assert np.isfinite(x[:, 1:, :10, 0]).sum() == 800
A = np.load(D / "p0.npz")
keep = np.isin(np.unique(np.r_[0:401:2, -50:0:10, 0:401:5]), ts)
a = np.repeat(A["a"][None, keep], 2, 0)
v = np.repeat(A["v"][None, keep], 2, 0)
f = np.concatenate([np.nan_to_num(v), np.zeros((2, 201, 2))], 2)
nets = loadnets(False)
out, m, c = infer(a, v, f, nets, arms)
b = a.copy()
b[:, 100:] = np.nan
w = v.copy()
w[:, 100:] = np.nan
assert np.allclose(
    infer(b, w, f, nets, ["live"])[0]["live"][:, :20], out["live"][:, :20]
)
for tag, k in [("integrated", "rate25"), ("hybrid", "frontOnly")]:
    assert np.allclose(
        out[tag][0][:, np.load(D / "groups.npz")["ids"][0]],
        np.load(D / (k + ".npy"))[0],
        atol=0.001,
    )
print("pass", arms)
