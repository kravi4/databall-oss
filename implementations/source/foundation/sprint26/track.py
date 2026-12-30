import numpy as np, os
from sim26 import D, times, grid
from learn import norm, fill


def trainpolicy():
    obs = np.load(os.environ["V25"] + "/pixels.npy")[:, 2:]
    z = np.load(os.environ["V25"] + "/M.npz")["x"][:, 4::5, :10]
    f = np.nan_to_num(obs[:, :-1, :, 3:8]).max(-1)
    X = np.stack(
        [np.ones_like(f), f, (f > 0.5).sum(-1, keepdims=True) / 10 + 0 * f], -1
    ).reshape(-1, 3)
    y = np.repeat(norm(np.diff(z, axis=1)).mean(2).reshape(-1), 14)
    np.save(D / "policy", np.linalg.solve(X.T @ X + np.eye(3), X.T @ y))


def schedule(o, kind, m, seed):
    # within the 25 Hz pool, causal
    n = len(o)
    keep = np.zeros((n, 201), bool)
    keep[:, 0] = True
    if kind == "random":
        keep[
            np.arange(n)[:, None],
            1 + np.random.default_rng(seed).random((n, 199)).argsort(1)[:, : m - 1],
        ] = True
        keep[:, -1] = True
    elif kind == "uniform":
        keep[:, np.rint(np.arange(1, m + 1) * 200 / m).astype(int)] = True
    else:
        left = np.full(n, m)
        last = np.zeros(n)
        age = np.zeros((n, 10))
        unc = age.copy()
        pred = age.copy()
        beta = np.load(D / "policy.npy")
        rate = np.zeros(n)
        for i in range(201):
            if i:
                pressure = (age**2 + 0.3 * unc + 0.25 * pred).max(1)
                mult = np.clip(
                    1.18
                    - 0.35 * pressure
                    - (0.18 * (rate - 3) if kind == "learned" else 0),
                    0.45,
                    1.5,
                )
                take = (left == 201 - i) | (
                    (left > 1) & ((i - last) >= mult * (201 - last) / left.clip(1))
                )
                keep[:, i] = take
                left -= take
                last = np.where(take, i, last)
                age += 0.04
            ix = keep[:, i]
            a = np.nan_to_num(o[ix, i])
            score = a[:, :, 3:8]
            f = score.max(-1)
            p = np.exp(25 * (score - f[..., None]))
            p /= p.sum(-1, keepdims=True)
            ent = -(p * np.log(p.clip(0.00001))).sum(-1)
            win = score.argmax(-1) + a[..., 0] * 5
            ok = (win[..., None] == np.arange(10)) & (f[..., None] > 0.5)
            age[ix] = np.where(ok.any(1), 0, age[ix])
            unc[ix] = (ent[..., None] * ok).max(1)
            pred[ix] = np.where(ok.any(1), 1, 0.65 * pred[ix])
            rate[ix] = beta[0] + beta[1] * f.mean(1) + beta[2] * (f > 0.5).sum(1) / 10
    assert (keep.sum(1) == m + 1).all()
    return keep


def track(o, b, ts, mode="all"):
    n, T = o.shape[:2]
    r = np.arange(n)[:, None]
    slots = np.arange(10)
    xy = np.full((n, T, 11, 2), np.nan, "f")
    xy[:, 0] = b
    conf = np.zeros((n, T, 10), "f")
    prev = b[:, :10].copy()
    age = np.zeros((n, 10), "f")
    app = np.zeros_like(age)
    oldpix = o[:, 0, :10, 1:3] * np.nan
    vel = np.zeros_like(prev)
    for j in range(T):
        a = o[:, j]
        v = np.nan_to_num(a)
        point = v[..., 11:13]
        ocr = v[..., 3:8]
        color = v[..., 8:11].mean(-1)
        age += (ts[j] - ts[max(0, j - 1)]) / 50
        pred = prev + vel * age.clip(max=0.25)[..., None]
        dist = norm(point[:, :, None] - pred[:, None])
        rad = 1 + 10 * age
        logits = 24 * ocr[..., slots % 5]
        if mode != "raw":
            logits -= np.minimum((dist / rad[:, None]) ** 2, 16)
            logits -= np.minimum(35 * (color[..., None] - app[:, None]) ** 2, 2) * (
                app[:, None] > 0
            )
            if mode != "noflow" and j and ts[j] - ts[j - 1] == 2:
                dif = norm(a[:, :, None, 16:] - oldpix[:, None])
                logits += np.nan_to_num(5 * np.exp(-0.025 * dif**2))
        eligible = (a[..., 0, None] == slots // 5) & (ocr.max(-1, keepdims=True) > 0.37)
        logits = np.where(eligible, logits, -200)
        w = np.exp(logits - logits.max(2, keepdims=True)) * eligible
        w /= w.sum(2, keepdims=True).clip(0.001)
        # global competition with slack for missing slots
        for _ in range(2 if mode != "raw" else 0):
            w /= w.sum(1, keepdims=True).clip(1)
            w /= w.sum(2, keepdims=True).clip(0.35)
        best = w.argmax(1)
        q = w[r, best, slots]
        x = point[r, best]
        d = norm(x - prev)
        ok = (q > 0.69) & (d < 2.3 + 19 * age)
        if mode == "raw":
            ok = q > 0.69
        if j:
            xy[:, j, :10] = np.where(ok[..., None], x, np.nan)
            xy[:, j, 10] = a[:, 0, 14:16]
            conf[:, j] = q * ok
            vel = np.where(
                ok[..., None],
                0.45 * vel
                + 0.55 * ((x - prev) / age[..., None].clip(0.02)).clip(-17, 17),
                vel,
            )
            prev = np.where(ok[..., None], x, prev)
            age = np.where(ok, 0, age)
        new = color[r, best]
        app = np.where(ok, np.where(app > 0, 0.8 * app + 0.2 * new, new), app)
        oldpix = np.where(ok[..., None], v[r, best, 1:3], np.nan)
    return xy, conf


def refine(x, ts, steps):
    # translation of inverse camera constrained to the marker/line estimate
    y = x.copy()
    delta = np.zeros_like(x[:, :, :1])
    ok = np.isfinite(x[..., 0])
    for _ in range(steps):
        z, _ = fill(y, ts, ts)
        r = ((z[:, :-2] + z[:, 2:]) * 0.5 - x[:, 1:-1])[:, :, :10]
        w = ok[:, 1:-1, :10] * (1 / (1 + (norm(np.nan_to_num(r)) / 0.55) ** 2))
        move = (np.nan_to_num(r) * w[..., None]).sum(2, keepdims=True) / (
            2 + w.sum(2, keepdims=True)[..., None]
        )
        delta[:, 1:-1] = 0.8 * move + 0.1 * (delta[:, :-2] + delta[:, 2:])
        y = x + delta
    return y


if __name__ == "__main__":
    trainpolicy()
