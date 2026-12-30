import gzip, json, os, torch, numpy as np
from pathlib import Path
from torch import nn
from links import dump

torch.set_num_threads(3)
torch.manual_seed(19)
rng = np.random.default_rng(19)
D = Path(os.environ["D"])


def sample(p):
    rows = json.load(gzip.open(p))
    out = []
    for k in [1, 3, 5, 10, 15, 25, 50, 75, 120]:
        n = k + 1
        ok = np.array(
            [
                r[0] == s[0]
                and 95 <= r[1] - s[1] <= 305
                and 95 <= s[2] - r[2] <= 305
                and r[3].keys() == s[3].keys()
                and len(r[3]) == 10
                for r, s in zip(rows, rows[1:])
            ]
        )
        ix = (
            np.where(np.convolve(ok.astype(int), np.ones(n + 4), "valid") == n + 4)[0]
            + 2
        )
        print(p.stem, k, len(ix), flush=True)
        for i in rng.choice(ix, min(500, len(ix)), replace=False):
            j = i + n
            h = rng.integers(i + 1, j)
            ids = sorted(rows[i][3])
            a, b, c, d, y = [
                np.array([rows[t][3][x][:2] for x in ids])
                for t in [i - 2, i, j, j + 2, h]
            ]
            dt = (rows[j][2] - rows[i][2]) / 1000
            u = (rows[h][2] - rows[i][2]) / 1000 / dt
            a, b, c, d = [v + rng.normal(0, 0.8, v.shape) for v in [a, b, c, d]]
            v = (b - a) * 1000 / (rows[i][2] - rows[i - 2][2])
            w = (d - c) * 1000 / (rows[j + 2][2] - rows[j][2])
            side = np.array([rows[i][3][x][2] for x in ids])
            adj = np.exp(-np.linalg.norm(b[:, None] - b[None, :], axis=2) / 10) * (
                1 - np.eye(10)
            )
            context = []
            for mask in [
                side[:, None] == side[None, :],
                side[:, None] != side[None, :],
            ]:
                weight = adj * mask
                context.append(weight @ v / weight.sum(1, keepdims=True))
            out.append(
                np.c_[
                    b / [94, 50],
                    (c - b) / dt / 10,
                    v / 10,
                    w / 10,
                    np.full(10, dt / 10),
                    np.full(10, u),
                    *[z / 10 for z in context],
                    y - (b + (c - b) * u),
                    y - b,
                    v * dt * u,
                    np.full(10, k),
                ]
            )
    return torch.Tensor(np.vstack(out))


parts = [sample(p) for p in sorted(D.glob("*.traj.gz"))]
train, cal, test = torch.cat(parts[:-2]), parts[-2], parts[-1]


def predict(m, z):
    a = m(z[:, :14])
    u = z[:, 9:10]
    return a[:, :2] * (4 * u * (1 - u)) * z[:, 8:9] * 10, a[:, 2].clamp(-2, 4).exp()


m = nn.Sequential(
    nn.Linear(14, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3)
)
opt = torch.optim.AdamW(m.parameters(), lr=0.003)
for epoch in range(15):
    for ix in torch.randperm(len(train)).split(1024):
        z = train[ix]
        mu, s = predict(m, z)
        loss = (
            (mu - z[:, 14:16]).square().sum(1) / s.square() / 2 + 2 * s.log()
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(epoch, loss.item(), flush=True)
with torch.no_grad():

    def err(z):
        mu, s = predict(m, z)
        return (mu - z[:, 14:16]).norm(dim=1), s

    e, s = err(cal)
    q = torch.quantile(e / s, 0.9)
    e, s = err(test)
    out = []
    for k in [1, 3, 5, 10, 15, 25, 50, 75, 120]:
        ix = test[:, -1] == k
        for name, a in [
            ("bridge", test[:, 14:16].norm(dim=1)),
            ("hold", test[:, 16:18].norm(dim=1)),
            ("velocity", (test[:, 16:18] - test[:, 18:20]).norm(dim=1)),
            ("learned", e),
        ]:
            out.append(
                dict(
                    mask=k,
                    model=name,
                    n=int(ix.sum()),
                    mean=float(a[ix].mean()),
                    hit=float((a[ix] <= 5).float().mean()),
                    coverage90=(
                        float((e[ix] <= s[ix] * q).float().mean())
                        if name == "learned"
                        else ""
                    ),
                )
            )
    dump("motion19", out)
    np.savez("weights/motion.npz", *[p.numpy() for p in m.parameters()], q=q.numpy())
