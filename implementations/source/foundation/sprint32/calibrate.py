from identity import *


def cache(i):
    a = np.load(R31 / f"p{i}.npz")["a"]
    patch = np.zeros((201, 14, 20, 20), np.uint8)
    with open(R31 / f"f{i}", "rb") as f:
        for t in range(201):
            im = cv.imdecode(
                np.frombuffer(f.read(int.from_bytes(f.read(4), "little")), np.uint8), 1
            )
            g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            # approximate crop centers from exposed R foot estimates
            ix = np.where(np.isfinite(a[t, :, 0]))[0]
            for j in ix:
                x, y = np.rint(a[t, j, 1:3]).astype(int)
                patch[t, j] = cv.getRectSubPix(g, (20, 20), (x - 0.5, y - 18.5))
    np.save(R / f"dev{i}", patch)


def target_loss(y, x):
    e = norm(y - x).reshape(len(y), 40, 2, 5)
    return e.max((1, 3)) + 0.8 * (e > 5).sum((1, 3)) + e.mean((1, 3))


def fit():
    X = []
    Y = []
    w = load()
    for i in range(150, 270, 10):
        a = np.stack([np.load(R31 / f"p{j}.npz")["a"] for j in range(i, i + 10)])
        h = np.load(R31 / f"out{i//30*30}.npz")["camCD"][i % 30 : i % 30 + 10]
        v = old.observations(a, None, h, True)
        ball = geo.project(h, a[:, :, :1, 14:16])[:, grid // 2, 0]
        d = classify(
            np.stack([np.load(R / f"dev{j}.npy") for j in range(i, i + 10)]), w
        )
        truth = np.load(R31 / "R.npy", mmap_mode="r")[i : i + 10, grid + 50, :10]
        p = recover(base_path(v), ball)
        if i == 150:
            y = np.load(R31 / "panel.npz")["CDF"][i : i + 10]
            np.testing.assert_allclose(
                pair(p, np.load(R31 / "groups.npz")["ids"][i : i + 10]), y, atol=0.0001
            )
        for c in [0, 1]:
            paths, mid = experts(v, d, ball, c)
            for q in paths[:4]:
                X.append(evidence(p, q, mid).reshape(-1, 12))
                Y.append((target_loss(q, truth) < target_loss(p, truth)).ravel())
        print(i, flush=True)
    x = np.vstack(X)
    y = np.concatenate(Y)
    n = 1600
    mu = x[:n].mean(0)
    sd = x[:n].std(0).clip(0.0001)
    z = np.c_[((x - mu) / sd).clip(-5, 5), np.ones(len(x))]
    b = np.zeros(z.shape[1])
    for _ in range(15):
        p = 1 / (1 + np.exp(-z[:n] @ b))
        b += np.linalg.solve(
            z[:n].T @ ((p * (1 - p))[:, None] * z[:n]) + 2 * np.eye(len(b)),
            z[:n].T @ (y[:n] - p) - 2 * b,
        )
    prob = 1 / (1 + np.exp(-z[n:] @ b))
    write(
        "gate",
        dict(
            n=n,
            holdout=len(y) - n,
            brier=((prob - y[n:]) ** 2).mean(),
            positive=y[n:].mean(),
            accept=(prob > 0.5).mean(),
        ),
    )
    np.savez("evidence/gate", mu, sd, b[:-1], b[-1])


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        with Pool(2) as pool:
            pool.map(cache, range(150, 270))
    else:
        fit()
