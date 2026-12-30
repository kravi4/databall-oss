from geometry import *

P = Path(os.environ["D29"])
T = np.load(R / "Q.npy", mmap_mode="r")
s = np.load(R / "groups.npz")["ids"]
truth = np.take_along_axis(T[:, grid + 50], s[:, None, :, None], 2)
hashes = lambda x: set(hashlib.sha256(t).digest() for t in x)
assert not hashes(T) & hashes(np.load(P / "P.npy", mmap_mode="r"))
frames = json.load(open("evidence/frames.json"))
assert len(set(frames)) == 1200 and all(
    sha(R / f"f{i}") == h for i, h in enumerate(frames)
)
camera = []
for i in range(0, 1200, 30):
    uv = np.stack([np.load(R / f"t{j}.npz")["uv"] for j in range(i, i + 30)])
    x = project(np.load(R / f"out{i}.npz")["camera"], uv)
    camera.extend(
        (np.linalg.norm(x - T[i : i + 30, times + 50, :10], axis=-1) > 3).any(2).mean(1)
    )
g = np.array(camera) > 0.1
alt = np.arange(1200) % 7 == 0
panel = np.load(R / "panel.npz")
W = np.random.default_rng(41).multinomial(1200, np.ones(1200) / 1200, 5000) / 1200


def rows(k):
    d = ((panel[k] - truth) ** 2).sum(-1)
    return np.stack(
        [(d <= 25).all((1, 2)) * 100, (d <= 25).mean((1, 2)) * 100, d.mean((1, 2))], 1
    )


def boot(v):
    b = W @ v
    b[:, 2] = np.sqrt(b[:, 2])
    return b


r = rows("ABCDE")
out = {}
for k in ["PABCDE", "PABCDEF", "ABCDE", "ACDE", "BCDE", "D"]:
    v = rows(k)
    out[k] = dict(
        delta=np.percentile(boot(r) - boot(v), [2.5, 97.5], axis=0).tolist(),
        counts=[
            [
                int(a.sum()),
                int((v[a, 0] > 0).sum()),
                int((v[a, 0] > 0).sum() - (r[a, 0] > 0).sum()),
            ]
            for a in (g, ~g, alt, ~alt)
        ],
        fix=int((r[:, 0] > v[:, 0]).sum()),
        loss=int((r[:, 0] < v[:, 0]).sum()),
    )
print(out)
Path("evidence/paired.json").write_text(json.dumps(out, indent=2))
