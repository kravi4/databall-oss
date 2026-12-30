from scene import *

d = Path(os.environ["D32"])
index = json.loads(Path("../sprint32/evidence/predictions.json").read_text())
assert all(sha(d / k) == h for k, h in index.items())
g = np.load(d / "groups.npz")["ids"]
y = np.take_along_axis(
    np.load(d / "S.npy")[:, grid + 50, :10], g[:, None, :, None], axis=2
)
chunks = [np.load(d / f"out{i}.npz") for i in range(0, 1200, 30)]
p = np.concatenate([z["BCDEF"] for z in chunks])
b = np.concatenate([z["bank"] for z in chunks], 1)


def error(a):
    return np.linalg.norm(
        np.take_along_axis(a, g[:, None, :, None], axis=2) - y, axis=-1
    )


e = error(p)
win = e.max((1, 2)) <= 5
oracle = np.stack([error(a).max((1, 2)) <= 5 for a in b]).any(0)
v = [
    100 * win.mean(),
    100 * (e <= 5).mean(),
    np.sqrt((e**2).mean()),
    100 * (np.load(d / "drift.npz")["F"] > 3).mean(),
    np.sort(e.max((1, 2)))[-120:].mean(),
]
assert np.allclose(v, [57.83, 97.10, 1.93, 0.40, 15.98], atol=0.005)
assert (oracle & ~win).sum() == 199
Path("evidence/replay.json").write_text(
    json.dumps(dict(S=list(map(float, v)), available=int(oracle.sum()), missed=199))
)
print(v)
