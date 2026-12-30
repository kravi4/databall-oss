from stimulus import *

P = Path(os.environ["D29"])


def feats(c, t, d, v):
    return np.stack(
        [
            np.ones_like(c),
            c,
            np.minimum(t, 25) / 25,
            np.minimum(d, 20) / 20,
            np.minimum(v, 4) / 4,
        ],
        -1,
    )


def fit():
    s = np.load(P / "groups.npz")["ids"]
    p = np.load(P / "panel.npz")
    T = np.load(P / "P.npy", mmap_mode="r")
    y = np.take_along_axis(T[:, grid + 50], s[:, None, :, None], 2)
    a, b = [np.linalg.norm(p[k] - y, axis=-1) for k in ["ABCDE", "ABCDEF"]]
    u = (a <= 5).all((1, 2))
    v = (b <= 5).all((1, 2))
    assert (
        u.sum() == 1022
        and v.sum() == 1004
        and (u & ~v).sum() == 29
        and (v & ~u).sum() == 11
    )
    hist = dict(
        old=[int(u.sum()), int(v.sum())],
        named=[(x <= 5).mean() for x in (a, b)],
        feet=[float(np.sqrt((x**2).mean())) for x in (a, b)],
    )
    vis = np.stack([np.load(P / f"t{i}.npz")["visible"][:1] for i in range(1200)])
    misses = ~np.take_along_axis(vis[:, 0], s, 1).all(1)
    hist["first_losses"] = [
        int((h & (a[:, 0].max(1) > 5)).sum()) for h in [u & ~v, v & ~u]
    ]
    hist["hidden"] = [int((h & misses).sum()) for h in [u & ~v, v & ~u]]
    hist["initial_changed"] = [
        int((h & (((a[:, 0] <= 5).all(1)) != ((b[:, 0] <= 5).all(1)))).sum())
        for h in [u & ~v, v & ~u]
    ]
    np.savez(R / "old_change.npz", lost=np.where(u & ~v), fixed=np.where(v & ~u))
    # fit preference for backcasting over holding first sighting on synthetic prefix censoring
    r = np.random.default_rng(41)
    X = []
    Y = []
    for i in range(12):
        t = r.integers(0, 28, (1200, 2))
        j = np.arange(len(y))[:, None]
        k = np.arange(2)
        c = r.uniform(0.35, 1, t.shape)
        x = p["ABCDE"][j, np.minimum(t // 5, 39), k].astype(float)
        z = p["ABCDE"][j, t // 5 + 1, k].astype(float)
        # Confidence-dependent corruption as a development stressor
        x += r.normal(size=x.shape) * (1 - c[..., None]) ** 2 * 4
        v0 = z - x
        v0 *= np.minimum(1, 3.5 / np.linalg.norm(v0, axis=-1).clip(0.001))[..., None]
        rev = x - v0 * np.minimum(1.4, t / 5)[..., None]
        d = np.linalg.norm(x - [72, 25], axis=-1)
        X.append(feats(c, t, d, np.linalg.norm(v0, axis=-1)).reshape(-1, 5))
        Y.append(
            (
                np.linalg.norm(rev - y[:, 0], axis=-1)
                < np.linalg.norm(x - y[:, 0], axis=-1)
            ).ravel()
        )
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    theta = np.zeros(5)
    for _ in range(8):
        w = 1 / (1 + np.exp(-X @ theta))
        theta += np.linalg.solve(
            (X.T * (w * (1 - w))) @ X + np.eye(5), X.T @ (Y - w) - theta
        )
    hist["coef"] = theta.tolist()
    print(hist)
    Path("evidence/prior.json").write_text(json.dumps(hist))


if __name__ == "__main__":
    fit()
