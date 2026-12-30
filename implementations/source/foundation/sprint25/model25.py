from vision25 import *

norm = lambda a: np.linalg.norm(a, axis=-1)


def schedule(obs, budget, kind, seed):
    n = len(obs)
    sel = np.zeros((n, 18), bool)
    sel[:, :2] = True
    if kind == "random":
        sel[
            np.arange(n)[:, None],
            2 + np.random.default_rng(seed).random((n, 15)).argsort(1)[:, : budget - 1],
        ] = True
        sel[:, 17] = True
    elif kind == "uniform":
        sel[:, 1 + np.rint(np.arange(1, budget + 1) * 16 / budget).astype(int)] = True
    else:
        w = json.loads(Path("evidence/policy.json").read_text())[
            [17, 27, 41].index(seed)
        ]
        j = np.ones(n, int)
        k = j - 1
        left = np.full(n, budget)
        for i in range(2, 18):
            count, c, pos = policy_data(np.where(sel[..., None, None], obs, np.nan))
            gain = features(count, c, pos, i, j, k) @ w
            uncertainty = (10 - count[np.arange(n), j]) * 2 + 15 * (
                1 - c[np.arange(n), j]
            )
            take = (left == 18 - i) | (
                (left > 1) & (gain + uncertainty > 34 * (18 - i) / left.clip(1) - 14)
            )
            k, j = np.where(take, j, k), np.where(take, i, j)
            left -= take
            sel[:, i] = take
    assert (sel.sum(1) == budget + 2).all()
    return sel


def track(raw, b, mode="full"):
    n = len(b)
    r = np.arange(n)[:, None]
    slots = np.arange(10)
    xy = np.full((n, 18, 10, 2), np.nan)
    conf = np.zeros(xy.shape[:-1])
    prob = np.zeros((n, 18, 14, 10), "f")
    app = np.zeros_like(xy[:, 0, :, :]).repeat(2, -1)[..., :3]
    mass = np.zeros((n, 10))
    prev = b.copy()
    age = mass.copy()
    for reverse in ([False, True] if mode == "full" else [False]):
        if reverse:
            age.fill(100)
        for i in (range(17, 1, -1) if reverse else range(18)):
            row = raw[:, i]
            valid = np.isfinite(row[..., 0])
            v = np.nan_to_num(row)
            p = v[..., 11:]
            a = v[..., 8:11]
            ocr = v[..., 3:8]
            logits = 30 * ocr[..., slots % 5]
            if mode != "raw":
                logits -= np.minimum(
                    4, 14 * norm(a[:, :, None] - app[:, None]) ** 2
                ) * (mass[:, None] > 0)
                if i >= 2:
                    logits -= np.minimum(
                        8,
                        (norm(p[:, :, None] - prev[:, None]) / (6 + 5 * age[:, None]))
                        ** 2,
                    )
                if reverse:
                    logits += np.log(prob[:, i] + 1e-8) * 0.65
            logits = np.where(v[..., 0, None] == slots // 5, logits, -500)
            z = np.exp(logits - logits.max(-1, keepdims=True))
            post = z / z.sum(-1, keepdims=True) * valid[..., None]
            prob[:, i] = post
            best = post.argmax(1)
            c = post[r, best, slots]
            ok = (c > 0.68) & (ocr.max(-1)[r, best] > 0.46)
            xy[:, i] = np.where(ok[..., None], p[r, best], np.nan)
            conf[:, i] = c * ok
            if not reverse:
                add = c * ok * (c > 0.9)
                app = (app * mass[..., None] + a[r, best] * add[..., None]) / (
                    mass + add
                ).clip(0.001)[..., None]
                mass += add
            if i >= 2:
                prev = np.where(ok[..., None], p[r, best], prev)
                age = np.where(ok, 0, age + 1)
    return xy[:, 2:], conf[:, 2:], prob


def phi(x, v, defense=True):
    opp = np.roll(x, 5, axis=1).reshape(-1, 2, 5, 2)
    d = opp[:, :, None] - x.reshape(-1, 2, 5, 1, 2)
    near = d[
        np.arange(len(x))[:, None, None],
        np.arange(2)[None, :, None],
        np.arange(5),
        norm(d).argmin(3),
    ].reshape(x.shape)
    return np.concatenate(
        [
            np.ones_like(v[..., :1]),
            v,
            (x - [76, 25]) / 20,
            near.clip(-8, 8) * defense / 5,
            np.broadcast_to(np.arange(10)[None, :, None] >= 5, v[..., :1].shape),
        ],
        -1,
    )


def fit():
    z = np.load(Path(os.environ["Z"]) / "L.npz")
    x = z["x"][:600, :, :10].copy()
    x[z["initial"][:600, 10, 0] < 47, ..., 0] = (
        94 - x[z["initial"][:600, 10, 0] < 47, ..., 0]
    )
    a = x[:, 5:-1].reshape(-1, 10, 2)
    X = phi(a, (a - x[:, :-6].reshape(a.shape)) / 5).reshape(-1, 8)
    y = (x[:, 6:].reshape(a.shape) - a).reshape(-1, 2)
    np.save(D / "ridge.npy", np.linalg.solve(X.T @ X + np.eye(8), X.T @ y))


def recover(b, xy, c, lag=80, hybrid=False, defense=True):
    n = len(b)
    y = np.full((n, 81, b.shape[1], 2), np.nan)
    y[:, 0] = b
    y[:, 5::5] = xy
    t = np.arange(81)[None, :, None]
    seen = np.isfinite(y[..., 0])
    lo = np.maximum.accumulate(np.where(seen, t, 0), 1)
    hi = np.minimum.accumulate(np.where(seen, t, 81)[:, ::-1], 1)[:, ::-1]
    hi = np.where((hi > 80) | (hi > t + lag), lo, hi)
    at = lambda u: np.take_along_axis(y, u[..., None], 1)
    w = ((t - lo) / (hi - lo).clip(1))[..., None]
    linear = at(lo) + w * (at(hi) - at(lo))
    if not hybrid:
        return linear[:, 1:]
    beta = np.load(D / "ridge.npy")
    x = b.astype(float)
    v = x * 0
    var = np.zeros_like(v[..., :1])
    pred = [x]
    unc = [var]
    for i in range(1, 81):
        # velocity per tick, diffusion variance grows with elapsed physical time
        dyn = phi(x, v, defense) @ beta
        v = 0.55 * v + 0.45 * dyn
        v *= np.minimum(1, 1.8 / norm(v).clip(0.001))[..., None]
        x = x + v
        var = var + 0.1 * (1.5 + 7 * norm(v)[..., None] ** 2)
        if i % 5 == 0:
            q = c[:, i // 5 - 1, :, None]
            R = 0.05 + 2 * (1 - q) ** 2
            residual = np.nan_to_num(y[:, i] - x)
            gain = var / (var + R) * (q > 0)
            v = v + 0.15 * gain * residual
            x = x + gain * residual
            var = (1 - gain) * var
        pred.append(x)
        unc.append(var)
    a = np.stack(pred, 1)
    u = np.stack(unc, 1)
    end = np.take_along_axis(a, hi[..., None], 1)
    bridge = a + w * (at(hi) - end)
    mix = np.where((hi == lo) & ~seen, 0.82, 0.32)[..., None] / (1 + 0.08 * u)
    return np.clip(linear + mix * (bridge - linear), [0, 0], [94, 50])[:, 1:]


if __name__ == "__main__":
    fit()
