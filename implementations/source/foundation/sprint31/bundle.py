from anchor import *


def bundle(f, hybrid):
    base = f["h"]
    learn = f["d"]
    x = f["raw"]
    z = f["learn"]
    if hybrid:
        conf = f["w"]
        mix = np.where(
            np.isfinite(z),
            np.where(np.isfinite(x) & (abs(x - z) < 2.5), 0.3 * x + 0.7 * z, z),
            x,
        )
        obs = np.where((conf > 0.12)[..., None], mix, x)
        strength = np.where(conf > 0.12, conf + 0.25, 0.5)
        init = np.where((learn[:, 9] > base[:, 9] - 12)[:, None], learn, base)
    else:
        obs = x
        strength = np.ones(x.shape[:2])
        init = base
    key = f["key"]
    obs = obs.copy()
    obs[:, 143:][key[:, 82:] == 0] = np.nan
    obs[:, 106:143][abs(init[:, 1]) > 0.26] = np.nan
    stripe = np.stack(
        [key[:, :45], np.broadcast_to(np.arange(91, 181, 2), key[:, :45].shape)], 2
    )
    obs = np.concatenate([obs, stripe], 1)
    strength = np.c_[strength, np.full(key[:, :45].shape, 1.5)]
    valid = np.isfinite(obs).all(2)
    seed = init[:, :9].copy()
    good = (
        (init[:, 9] > 95)
        & (abs(seed[:, 0] - 1.16) < 0.37)
        & (abs(seed[:, 4] - 2.63) < 1.15)
    )
    sides = valid[:, 106:180].reshape(len(seed), 2, 37).sum(2)
    good &= (sides.min(1) > 10) & (abs(seed[:, 1]) < 0.25)
    if good.any():
        for j in range(9):
            seed[:, j] = np.interp(
                np.arange(len(seed)), np.flatnonzero(good), seed[good, j]
            )
    else:
        seed[:, 0] = 1.04
        seed[:, 1:3] = 0
    jump = np.abs(np.diff(seed, axis=0))
    cut = (jump[:, 1] > 0.09) | (jump[:, 5] > 0.07) | (jump[:, 2] > 0.105)
    # Keep adjacent parameters coupled except at discontinuities
    prior = np.array([1.14, 0, 0, 0, 2.61, 0.08, 0, 0, -0.01])
    penalty = np.array([0.02, 0.02, 0.01, 0.02, 0.02, 0.015, 0.08, 0.07, 0.45])
    temporal = np.array([4, 2, 5, 2, 5, 4, 5, 4, 2])
    m = np.arange(obs.shape[1])
    u = m >= 106
    s = np.where((m < 53) | ((m >= 106) & (m < 143)), -1.0, 1.0)
    s[180:] = 4.5 / 23.5
    a, b = ((np.nan_to_num(obs) - [240, 144]) / 240).transpose(2, 0, 1)
    r = a * a + b * b
    p = seed.copy()
    p[sides.min(1) < 10, 0] = 1.025
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mid = (np.nanmedian(key[:, :45], 1) - 240) / 240
        right = (np.nanmedian(obs[:, 143:180, 0], 1) - 240) / 240
    uncertain = (sides.min(1) < 10) | ~good
    ax = np.clip((1 - 4.5 / 23.5) / np.maximum(0.5, right - mid), 0.94, 1.47)
    p[uncertain, 0] = np.nan_to_num(ax, nan=1.055)[uncertain]
    p[uncertain, 1] = 0
    p[uncertain, 2] = np.nan_to_num(4.5 / 23.5 - p[:, 0] * mid)[uncertain]
    reliable = (init[:, 9] > 72) & (abs(init[:, 4] - 2.7) < 0.85)
    p[reliable, 3:] = init[reliable, 3:9]
    p[uncertain, 6:] = [0, -0.13, -0.01]
    history = []
    for scale in [0.19, 0.135, 0.10, 0.08, 0.055, 0.04, 0.03, 0.025, 0.025]:
        radial = 1 + p[:, 8:9] * r
        c = np.where(u, p[:, 2:3], p[:, 5:6])
        # Jacobian of implicit reprojection including the radial numerator
        J = np.stack(
            [
                u * a,
                u * b,
                u * radial,
                ~u * a,
                ~u * b,
                ~u * radial,
                -s * a,
                -s * b,
                (c - s) * r,
            ],
            2,
        )
        error = (J @ p[..., None])[..., 0] - s - c * p[:, 8:9] * r
        wt = strength * valid / (1 + (error / scale) ** 2) ** 2
        jt = J.transpose(0, 2, 1) * wt[:, None]
        gradient = (jt @ error[..., None])[..., 0] + penalty * (p - prior)
        edge = (~cut)[:, None] * temporal
        force = edge * np.diff(p, axis=0)
        gradient[:-1] -= force
        gradient[1:] += force
        diag = np.broadcast_to(penalty, p.shape).copy()
        diag[:-1] += edge
        diag[1:] += edge
        step = np.linalg.solve(jt @ J + np.eye(9) * diag[:, None], gradient[..., None])[
            ..., 0
        ]
        p -= 0.8 * step
        p[:, 8] = p[:, 8].clip(-0.095, 0.075)
        history.append(np.mean(abs(step)))
    return np.c_[p, wt.sum(1)], np.r_[history, cut.sum(), (~good).sum()]


def fixture():
    from arena import camera, render

    rng = np.random.default_rng(218)
    x = np.load(Path(os.environ["D30"]) / "Q.npy", mmap_mode="r")[43, 50 + times]
    for j in [1205, 1206, 1210]:
        keys = []
        raw = []
        learn = []
        conf = []
        uv = []
        for t, pos in zip(times, x):
            image, _, pts = render(pos, j, t / 25, True)
            im = cv.imdecode(np.frombuffer(image, np.uint8), 1)
            keys.append(marks(im))
            foot = np.partition(im[74:192:6, ::8, 0].flatten(), 945)[945]
            raw.append(
                geo.borders(cv.inRange(im, (int(foot) + 30, 165, 175), (255, 255, 255)))
            )
            v, w = points(im, train_w)
            uv.append(pts[:10])
            learn.append(v)
            conf.append(w)
        f = dict(
            key=np.stack(keys),
            raw=np.stack(raw),
            learn=np.stack(learn),
            w=np.stack(conf),
            h=geo.solve(np.stack(raw)),
            d=geo.solve(np.stack(learn)),
        )
        np.savez(R / f"dev{j}", **f, uv=uv, X=x[:, :10])
        for p in [f["h"], f["d"], bundle(f, True)[0]]:
            e = np.linalg.norm(
                geo.project(p[None], np.stack(uv)[None])[0] - x[:, :10], axis=-1
            )
            print(j, np.percentile(e, [50, 95]), np.mean(e.max(1) > 3))
        assert np.isfinite(e).all() and np.median(e) < 0.8


if __name__ == "__main__":
    train_w = np.load("evidence/line.npy")
    fixture()
