"""After-lock audit: remove the temporal camera context at tick zero only."""

from recover import *

T = np.load(D / "O.npy", mmap_mode="r")[:, 50:]
meta = np.load(D / "groups.npz")
s = meta["ids"]
ts = np.arange(201) * 2
h = np.load(D / "camera.npy")
nets = loadnets(False)
u = []
b0 = []
legacy = np.load(D / "initsingle.npz")["b"]
for i in range(0, 1200, 200):
    sl = slice(i, i + 200)
    batch = [dict(np.load(D / f"p{j}.npz")) for j in range(i, i + 200)]
    o = np.stack([a["a"][5:] for a in batch])[:, ::1][:, times[5:] % 2 == 0]
    v = np.stack([a["v"][5:6] for a in batch])
    b = initialize(map_pixels(o[:, :1], v), ts[:1])[0]
    b0.append(b)
    a = map_pixels(o, h[sl])
    x, c = evidence(a, ts)
    x[:, 0] = b
    u.append(pair(decode(repair(x, ts), ts, nets)[0], s[sl]))
p = np.concatenate(u)
y = pair(T[:, grid], s)
r = rows(p, y, np.ones((1200, 40), bool))
np.save(D / "strictSingle.npy", p)
main = np.load(D / "rate25.npy")
fail = norm(main - y) > 5
err = norm(main - y)
idx = fail.any(2).argmax(1)
other = norm(main - y[:, :, ::-1])
nearest = (other < err) & (other <= 5) & fail
z = dict(
    strictSingle=stats(r, meta["call"] == 3),
    changed=int((np.concatenate(b0) != legacy).any((1, 2)).sum()),
    failedFirst=int(fail[:, 0].any(1).sum()),
    failedFirstSecond=int(fail[:, :5].any((1, 2)).sum()),
    points=int(fail.sum()),
    wrongPartner=int(nearest.sum()),
    tailShare=(err[fail] ** 2).sum() / (err**2).sum(),
)
print(z)
Path("evidence/boundary.json").write_text(json.dumps(z, default=lambda a: a.tolist()))
