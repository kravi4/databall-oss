from camera import *

slots = np.arange(10)


def pooled(a, score):
    # bound the influence of correlated observations by sampling sparse offsets
    x = a[..., 11:13]
    ap = a[..., 8:11]
    team = a[..., 0]
    s = score.copy()
    for dt in [1, 3, 6, 10]:
        q = team[:, dt:, :, None] == team[:, :-dt, None, :]
        dist = x[:, dt:, :, None] - x[:, :-dt, None, :]
        da = ap[:, dt:, :, None] - ap[:, :-dt, None, :]
        z = np.exp(
            -np.nan_to_num((dist * dist).sum(-1), nan=100) / (1 + 0.26 * dt) ** 2
            - np.minimum(1, np.nan_to_num((da * da).sum(-1)))
        )
        z *= q * 0.55
        s[:, dt:] += z @ score[:, :-dt]
        s[:, :-dt] += z.swapaxes(-1, -2) @ score[:, dt:]
    return s / (s.sum(-1, keepdims=True) + 0.014)


def choose(a, post, cut):
    # crop argmax and per-name competition without replacement
    k = a[..., 0] * 5 + post.argmax(-1)
    votes = np.where(k[..., None] == slots, post.max(-1, keepdims=True), 0)
    ix = votes.argmax(2)
    w = votes.max(2)
    xy = np.take_along_axis(a[..., 11:13], ix[..., None], 2)
    ok = w > cut
    return np.where(ok[..., None], xy, np.nan), np.where(ok, w, 0)


def prune(p):
    x, w = p
    sup = np.zeros_like(w)
    for dt in (1, 3, 6, 10, 15):
        hit = norm(x[:, dt:] - x[:, :-dt]) < 1.05 + 0.67 * dt
        sup[:, dt:] += hit
        sup[:, :-dt] += hit
    drop = (sup < 2) | ((sup < 4) & (w < 0.88))
    return np.where(drop[..., None], np.nan, x), np.where(drop, 0, w)


def global_path(proposals):
    # independent team paths, injective states, exact Viterbi over the proposed graph
    x, w = [np.stack(seq, 2) for seq in zip(*proposals)]
    n, t, k = w.shape[:3]
    xx = (
        x.reshape(n, t, k, 2, 5, 2)
        .transpose(0, 3, 1, 2, 4, 5)
        .reshape(2 * n, t, k, 5, 2)
    )
    ww = w.reshape(n, t, k, 2, 5).transpose(0, 3, 1, 2, 4).reshape(2 * n, t, k, 5)
    dp = old.viterbi(xx, ww)
    idx = old.trace(dp, t)
    take = (np.arange(n * 2)[:, None], np.arange(t), idx)
    y = xx[take].reshape(n, 2, t, 5, 2).transpose(0, 2, 1, 3, 4).reshape(n, t, 10, 2)
    v = ww[take].reshape(n, 2, t, 5).transpose(0, 2, 1, 3).reshape(n, t, 10)
    return prune((y, v))


def recover(obs, ball):
    x, w = obs
    y, h, s = old.bridge(x, w, 201, True, True)
    return joint(y, h, s, ball)[0].astype("f")


def base_path(a):
    prop = old.proposals(a, old.cues(a))
    return old.gather(prop, old.viterbi(*prop), 201)


def experts(a, digit, ball, mode):
    raw = np.nan_to_num(a[..., 3:8])
    if mode:
        z = 0.87 * digit[..., :5] + 0.13 * raw
        z *= np.isfinite(a[..., 0, None])
    else:
        z = raw
    mid = pooled(a, z)
    mixed = 0.26 * z + 0.74 * mid
    quick = choose(a, mixed, 0.6)
    loose = choose(a, mid, 0.48)
    tight = choose(a, mixed, 0.91)
    strict = prune(choose(a, mixed, 0.72))
    conservative = prune(tight)
    alt = prune(loose)
    # alternate interpretations kept separate through interpolation of gaps
    branch = [quick, alt, conservative, strict]
    global_single = global_path([quick, strict])
    global_multi = global_path(branch)
    return [
        recover(q, ball)
        for q in [quick, strict, global_single, global_multi, alt, conservative]
    ], mid


def evidence(p, q, mid):
    # gate whole teams to avoid merging incompatible assignments
    def block(y):
        return y.reshape(len(y), 40, 2, 5, 2)

    def stats(y):
        speed = norm(np.diff(block(y), axis=1))
        return [
            speed.max((1, 3)),
            speed.mean((1, 3)),
            (speed > 4).mean((1, 3)),
            norm(np.diff(block(y), n=2, axis=1)).mean((1, 3)),
        ]

    d = norm(block(p) - block(q))
    return np.stack(
        [
            *stats(p),
            *stats(q),
            d.max((1, 3)),
            d.mean((1, 3)),
            (d > 5).mean((1, 3)),
            np.broadcast_to(mid.max(-1).mean((1, 2))[:, None], (len(p), 2)),
        ],
        -1,
    )


def route(p, q, mid, gate):
    x = evidence(p, q, mid)
    mu, sd, b, c = gate
    z = ((x - mu) / sd).clip(-5, 5) @ b + c
    prob = 1 / (1 + np.exp(-z))
    return np.where(np.repeat(prob > 0.50, 5, axis=1)[:, None, :, None], q, p), prob
