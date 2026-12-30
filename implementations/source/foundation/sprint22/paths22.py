import numpy as np, itertools, os
from pathlib import Path

O = Path(os.environ["O"])
norm = lambda a: np.linalg.norm(a, axis=-1)


def take(x, i):
    return x[
        np.arange(len(i))[:, None, None],
        np.arange(x.shape[1])[None, :, None],
        i[:, None],
    ]


def mask(x, i):
    y = x.copy()
    y[np.arange(len(i))[:, None], :, i] = 0
    return y


def cap(v, limit):
    return v * np.minimum(1, limit / np.maximum(norm(v)[..., None], 1e-7))


def predict(y, s, pre=None, hist=None, lag=39, end=None, branch=True, team=True):
    n, h = len(y), 40
    k = s.shape[1]
    left = s[:, 0] < 5
    ids = 5 * left[:, None] + np.arange(5)
    opp = take(y, ids)
    own = take(y, (~left[:, None]) * 5 + np.arange(5))
    rim = np.stack(
        [np.where(opp[..., 0].mean(2) > 47, 88.75, 5.25), np.full((n, h), 25)], 2
    )
    offset = cap(rim[:, :, None] - opp, 2.85)
    q = opp + np.where(left, -1, 1)[:, None, None, None] * offset
    # Defensive inertia lags the cutter
    q[:, 1:] += np.where(left, 0.4, -0.42)[:, None, None, None] * np.diff(opp, axis=1)
    valid = ~(s[:, :, None] % 5 == np.arange(5)).any(1)
    d = norm(q[:, :, :, None] - own[:, :, None])
    d = np.where(valid[:, None, None], d, 100)
    residual = d.min(3)
    states = np.array(list(itertools.permutations(range(5), k)))
    z = q[:, :, states]
    # Visible team explains remaining assignments. Relax exclusivity for traps.
    occupied = (states[:, :, None] == np.arange(5)).any(1)
    costs = np.minimum(d, 10)
    fit = (
        np.where(occupied[None, None, :, :, None], 10, costs[:, :, None]).min(3).sum(3)
    )
    raw = residual[:, :, states].clip(0, 10).sum(3) * 0.22
    if team:
        raw -= 0.56 * fit
    if pre is not None:
        b = take(pre, s)
        init = b[:, -1] + b[:, -1] - b[:, -2]
        raw[:, 0] -= norm(z[:, 0] - init[:, None]).sum(2) * 1.45
    if hist is not None:
        b = take(hist.reshape(n, -1, 11, 2), s)
        other = take(hist.reshape(n, -1, 11, 2), ids)
        affinity = np.minimum(norm(b[:, :, :, None] - other[:, :, None]), 12).mean(1)
        signature = lambda u: np.stack(
            [norm(np.diff(u, axis=1)).mean(1), norm(np.diff(u, n=2, axis=1)).mean(1)],
            -1,
        )
        compat = affinity + 0.7 * norm(
            signature(b)[:, :, None] - signature(other)[:, None]
        )
        cost = sum(compat[:, j, states[:, j]] for j in range(k))
        raw[:, 0] -= cost * 1.3
        raw -= cost[:, None] * 0.08 + norm(z - b.mean(1)[:, None, None]).sum(3) * 0.009
    if end is not None:
        assert lag == 39
        raw[:, -1] -= norm(z[:, -1] - take(end[:, None], s)).sum(2)
    raw = raw.clip(-250, 50)
    em = np.exp((raw - raw.max(2, keepdims=True)).clip(-60, 0))
    change = (states[:, None] != states[None]).sum(2)
    normal = lambda p: p / np.maximum(1e-100, p.sum(-1, keepdims=True))
    trans = []
    alpha = [normal(em[:, 0])]
    for i in range(1, h):
        surprise = np.mean(np.abs(residual[:, i] - residual[:, i - 1]), 1)
        penalty = np.clip(6 - 1.3 * surprise, 2, 6) if team else np.full(n, 5.0)
        jump = norm(z[:, i - 1, :, None] - z[:, i, None]).clip(0, 16).sum(3)
        mat = (
            np.exp(-penalty[:, None, None] * change - 0.67 * jump)
            if branch
            else np.broadcast_to(np.eye(len(states)), jump.shape)
        )
        # keep incumbent and plausible alternatives
        mat = np.where(mat >= mat.max(2, keepdims=True) * 1e-8, mat, 0)
        mat = normal(mat)
        trans.append(mat)
        alpha.append(normal(np.einsum("bi,bij->bj", alpha[-1], mat) * em[:, i]))
    post = np.stack(alpha, 1)
    if lag:
        beta = np.ones_like(em[:, 0])
        for i in range(h - 2, -1, -1):
            if lag < 39:
                beta = np.ones_like(beta)
            for j in range(min(i + lag, h - 1) - 1 if lag < 39 else i, i - 1, -1):
                beta = normal(np.einsum("bij,bj->bi", trans[j], beta * em[:, j + 1]))
            post[:, i] = normal(alpha[i] * beta)
    mean = (post[..., None, None] * z).sum(2)
    # preserve diverse initial matchups by tracing the best successors
    rr = np.arange(n)[:, None]
    order = post[:, 0].argsort(1)[:, ::-1][:, :8]
    paths = [z[:, 0][rr, order]]
    for i in range(1, h):
        order = (trans[i - 1][rr, order] * post[:, i, None]).argmax(2)
        paths.append(z[:, i][rr, order])
    paths = np.stack(paths, 2)
    mode = z[np.arange(n)[:, None], np.arange(h), post.argmax(2)]

    def smooth(x):
        a = x.copy()
        for i in range(1, h):
            a[:, i] = a[:, i - 1] + cap(0.76 * (x[:, i] - a[:, i - 1]), 3.13)
        if lag == 39:
            for i in range(h - 2, -1, -1):
                a[:, i] += 0.21 * (a[:, i + 1] - a[:, i])
        return a.clip([0, 0], [94, 50])

    return np.stack([smooth(mean), smooth(mode), smooth(paths[:, 0])], 1), paths, post
