import numpy as np
from metrics24 import ticks, uniform


def bridge(initial, times, fix, lag=80):
    n = len(times)
    r = np.arange(n)[:, None]
    times = np.c_[np.zeros(n, int), times]
    f = np.concatenate([initial[:, None], fix], 1)
    lo = (ticks[None, :, None] >= times[:, None]).sum(2) - 1
    hi = (lo + 1).clip(max=times.shape[1] - 1)
    hi = np.where(times[r, hi] <= ticks + lag, hi, lo)
    w = ((ticks - times[r, lo]) / np.maximum(1, times[r, hi] - times[r, lo]))[
        ..., None, None
    ]
    return f[r, lo] * (1 - w) + f[r, hi] * w


def reassociate(init, fix):
    # two possible name permutations per appearance, globally minimize squared travel
    n = len(init)
    r = np.arange(n)
    prev = np.stack([init, init], 1)
    score = np.zeros((n, 2))
    arcs = []
    for f in fix.transpose(1, 0, 2, 3):
        state = np.stack([f, f[:, ::-1]], 1)
        cost = ((prev[:, :, None] - state[:, None]) ** 2).sum((-2, -1)) + score[
            :, :, None
        ]
        arcs.append(cost.argmin(1))
        score = cost.min(1)
        prev = state
    j = score.argmin(1)
    out = []
    for i in reversed(range(len(arcs))):
        out.append(np.where(j[:, None, None] == 1, fix[:, i, ::-1], fix[:, i]))
        j = arcs[i][r, j]
    return np.stack(out[::-1], 1)


def schedule(m, risk):
    n = len(risk)
    # select high-risk slots, regularize uncovered temporal distance
    picks = np.zeros((n, 16), bool)
    picks[:, -1] = True
    g = np.arange(1, 17)
    for _ in range(m - 1):
        near = np.minimum(np.where(picks[:, None], abs(g[:, None] - g), 99).min(2), g)
        a = near * (1 + risk)
        picks[np.arange(n), a.argmax(1)] = True
    return (np.where(picks)[1].reshape(n, m) + 1) * 5


def oracle(y, s, edges, prior):
    left = s[:, 0] < 5
    opp = np.where(left[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
    ix = (s % 5)[:, None, :, None]
    w = np.where(
        left[:, None, None, None],
        edges[:, :, None, :] == ix,
        (np.arange(5) == np.take_along_axis(edges[:, :, None, :], ix, axis=3)),
    )
    mark = np.einsum("ntkj,ntjc->ntkc", w.astype(float), opp) / w.sum(
        3, keepdims=True
    ).clip(1)
    rim = np.stack(
        [np.where(opp[..., 0].mean(2) > 47, 88.75, 5.25), np.full((len(s), 80), 25)], 2
    )
    delta = rim[:, :, None] - mark
    target = mark + np.where(left, -1.0, 1.0)[:, None, None, None] * delta * np.minimum(
        1, 2.9 / np.linalg.norm(delta, axis=3, keepdims=True).clip(0.01)
    )
    return np.where(w.any(3, keepdims=True), target, prior)


def events(st, dy, event, actors, mode):
    # isolate presence, location in time, and participant roles
    flag = event.any(1, keepdims=True)
    if mode == "class":
        event = np.broadcast_to(flag, event.shape)
    if mode == "time":
        return np.where(event.any(2)[:, :, None, None], dy, st)
    if mode == "actor":
        return np.where(actors[..., None], dy, st)
    if mode == "shift":
        event = np.pad(event, ((0, 0), (5, 0), (0, 0)))[:, :80]
    if mode == "wrong":
        event = event[:, :, [0, 1, 3, 2, 5, 4, 6, 7]]
    if mode == "missing":
        event = event.copy()
        event[::2] = False
    weight = event[:, :, [2, 4]].any(2) * 0.85 + 0.15 * event[:, :, [0, 1, 7]].any(2)
    if mode == "joint":
        weight = weight[:, :, None] * actors
    else:
        weight = weight[:, :, None]
    return st + (dy - st) * weight[..., None]
