from run import *


def compare(i, nets):
    ids = np.load(R / "groups.npz")["ids"][i : i + 40]
    g = [dict(np.load(R / f"t{j}.npz")) for j in batch(i)]
    h, vis, uv = [np.stack([x[k] for x in g]) for k in ["h", "visible", "uv"]]
    T = np.load(R / "P.npy", mmap_mode="r")[i : i + 40, ts + 50]
    y = pair(np.load(R / "P.npy", mmap_mode="r")[i : i + 40, grid + 50], ids)
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in batch(i)])
    mapped = map_pixels(a, h)
    dist = norm(a[:, :, :, None, 1:3] - uv[:, :, None])
    valid = (dist <= 6) & (a[..., 0, None] == slots // 5)
    order = np.where(valid, dist, 1000).reshape(40, 201, -1).argsort(2, kind="stable")
    winner = np.full(a.shape[:3], -1)
    taken = np.zeros_like(vis)
    r = np.arange(40)[:, None]
    j = np.arange(201)
    for step in range(int(valid.sum((2, 3)).max())):
        u = order[:, :, step] // 10
        l = order[:, :, step] % 10
        ok = valid[r, j, u, l] & ~taken[r, j, l] & (winner[r, j, u] < 0)
        winner[r, j, u] = np.where(ok, l, winner[r, j, u])
        taken[r, j, l] |= ok
    pred = {}

    def both(x, full):
        init = initialize(x[:, :26], ts[:26])[0]
        path = evidence(x, ts)[0]
        path[:, 0] = init
        out = []
        for k, q in enumerate([path, track(x, init, ts)[0]]):
            if full:
                q[:, 1:, :10] = np.where(vis[:, 1:, :, None], q[:, 1:, :10], np.nan)
            path = refine(q, ts, 3) if k else repair(q, ts)
            if full:
                path[:, :, 10] = T[:, :, 10]
                path[:, 1:, :10] = np.where(
                    (vis[:, 1:] & ~vis[:, :-1])[..., None],
                    T[:, 1:, :10],
                    path[:, 1:, :10],
                )
            out.append(pair(decode(path, ts, nets)[0], ids))
        return out

    mapped[..., 3:8] = (winner[..., None] >= 0) & (
        winner[..., None] % 5 == np.arange(5)
    )
    pred["BC"], pred["hybridBC"] = both(mapped, False)
    exact = np.full_like(a, np.nan)
    exact[:, :, :10, 0] = np.where(vis, slots // 5, np.nan)
    exact[:, :, :10, 1:3] = np.where(vis[..., None], uv, np.nan)
    exact[:, :, :10, 3:8] = np.eye(5)[slots % 5] * vis[..., None]
    exact[:, :, 0, 14:16] = a[:, :, 0, 14:16]
    bothp = np.stack(both(map_pixels(exact, h), True))
    d = ((bothp - y) ** 2).sum(-1)
    best = np.lexsort((d.sum((2, 3)), (d > 25).sum((2, 3))), axis=0)[0]
    pred["ABCDEFG"] = bothp[best, np.arange(40)]
    q = confidence(a)
    correct = (a[..., 0] * 5 + a[..., 3:8].argmax(-1)) == winner
    return (
        pred,
        np.stack(
            [
                np.histogram(
                    q[np.isfinite(a[..., 0])],
                    np.linspace(0, 1, 11),
                    weights=w[np.isfinite(a[..., 0])],
                )[0]
                for w in [np.ones_like(q), q.astype(float), correct.astype(float)]
            ]
        ),
        winner,
    )
