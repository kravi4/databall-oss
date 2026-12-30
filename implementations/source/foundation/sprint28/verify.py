from factor import *
import csv

E = Path("evidence")
f = json.loads((E / "failure.json").read_text())
res = json.loads((E / "results.json").read_text())
z = np.load(O / "groups.npz")
T = np.load(O / "O.npy", mmap_mode="r")[:, 50:]
truth = pair(T[:, grid], z["ids"])
errors = []
for k, base in enumerate(bank[:2]):
    a = np.concatenate(
        [np.load(R / f"part{i}.npz")["p"][:, k] for i in range(0, 1200, 100)], 1
    )
    d = ((a - truth) ** 2).sum(-1)
    errors.append(d)
    assert np.max(abs(a[0] - np.load(O / (base + ".npy")))) < 0.001
    if k:
        continue
    raw = np.stack([np.load(O / f"p{i}.npz")["a"][keep, 0, 14:16] for i in range(1200)])
    h = np.load(O / "camera.npy")
    y = (raw[..., 1] - 43) / (4.15 - 0.002 * raw[..., 1])
    x = (raw[..., 0] * (1 + 0.002 * y) - h[..., 1] * (y - 25) - h[..., 2]) / h[..., 0]
    b = np.stack([x, y], -1)
    b[:, 0] = np.load(O / "initrate25.npz")["b"][:, 10]
    b = repair(b[:, :, None], query)
    goal = ((truth - T[:, grid, 10:11]) ** 2).sum(-1).argmin(-1)
    proxy = {}
    for mask, q in [(0, b), (16, T[:, query, 10:11])]:
        ball = fill(q, query, grid)[0]
        hit = ((a[mask] - ball) ** 2).sum(-1).argmin(-1) == goal
        proxy[str(mask)] = [
            float(hit.mean()),
            float(hit[z["call"] == 3].mean()),
            float(np.sqrt(((ball - T[:, grid, 10:11]) ** 2).sum(-1).mean())),
        ]
for k, base in enumerate(bank[:2]):
    v = (errors[k] <= 25).all((2, 3))
    u = np.concatenate([v, v | (errors[1 - k] <= 25).all((2, 3))])
    for i, row in enumerate(res[base]["arms"].values()):
        assert u[i].sum() == row["n"] == row["fix"] - row["hurt"] + u[0].sum()
        assert sum(row["first"]) == 1200 - row["n"]
    assert len(res[base]["interactions"]) == 21
with open(R / "audit.csv") as fp:
    ids = [int(row["roster"]) for row in csv.DictReader(fp)]
assert (
    ids == np.where(errors[0][0].max((1, 2)) > 25)[0].tolist()
    and sum(f["counts"]) == 526
)
assert all(q["n"] <= 1200 for q in res["selection"].values())
print("256 continuity cells and 526 failure records checked", proxy)
(E / "proxy.json").write_text(json.dumps(proxy))
