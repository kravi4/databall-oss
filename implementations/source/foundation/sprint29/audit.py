from panel import *

p = np.load(R / "panel.npz")
s = np.load(R / "groups.npz")["ids"]
T = np.load(R / "P.npy", mmap_mode="r")
y = np.take_along_axis(T[:, grid + 50], s[:, None, :, None], 2)


def good(k):
    return np.linalg.norm(p[k] - y, axis=-1) <= 5


a, b = good("ABCDE"), good("ABCDEF")
u = a.all((1, 2))
v = b.all((1, 2))
m = ~np.take_along_axis(
    np.stack([np.load(R / f"t{i}.npz")["visible"][0] for i in range(1200)]), s, 1
).all(1)
delta = v.astype(int) - u
ix = np.random.default_rng(41).multinomial(1200, np.ones(1200) / 1200, 5000)
d = dict(
    added=int((delta == 1).sum()),
    lost=int((delta == -1).sum()),
    missing_added=int(((delta == 1) & m).sum()),
    missing_lost=int(((delta == -1) & m).sum()),
    ci=np.percentile(ix @ delta / 12, [2.5, 97.5]).tolist(),
    first=int((~b[:, 0].all(1)).sum()),
    crossings=int((np.linalg.norm(y[:, :, 0] - y[:, :, 1], axis=-1).min(1) < 2).sum()),
    hits=int(b.sum()),
)
print(d)
Path("evidence/audit.json").write_text(json.dumps(d))
hashes = json.load(open("evidence/frames.json"))
assert len(hashes) == 1200 == len(set(hashes))
for i, h in enumerate(hashes):
    assert sha(R / f"f{i}") == h
print("1200 movie digests verified")
