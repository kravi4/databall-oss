from percept import D, times, grid, np, os, json, Path, H, warp
from bench import decode, loadnets, pair, rows, stats, norm
from track import track, refine
from learn import fill


def stabilize(v, ts, mode="offline"):
    # cut-aware regression on normalized inverse-camera coefficients
    a = v.copy()
    valid = np.isfinite(v[..., 0])
    n = len(a)
    if mode == "independent":
        return a
    for j in range(1, len(ts)):
        prev = a[:, j - 1]
        present = v[:, j]
        d = abs(prev - present)
        close = (d[:, 0] < 0.35) & (d[:, 1] < 0.35) & (d[:, 2] < 25)
        w = 0.22 * np.exp(-np.nan_to_num(d[:, 2]) / 12)
        a[:, j] = np.where(
            close[:, None], w[:, None] * prev + (1 - w[:, None]) * present, present
        )
        if j == 1:
            age = np.zeros(n)
        age = np.where(valid[:, j], 0, age + ts[j] - ts[j - 1])
        a[:, j] = np.where((~valid[:, j] & (age <= 10))[:, None], prev, a[:, j])
    if mode == "offline":
        rev = stabilize(v[:, ::-1], -ts[::-1], "forward")[:, ::-1]
        a = np.where(
            np.isfinite(a), np.where(np.isfinite(rev), (a + rev) * 0.5, a), rev
        )
    return a


def map_pixels(o, v):
    a = o.copy()

    def xy(q):
        y = (q[..., 1] - 43) / (4.15 - 0.002 * q[..., 1])
        x = (
            q[..., 0] * (1 + 0.002 * y) - v[..., 1, None] * (y - 25) - v[..., 2, None]
        ) / v[..., 0, None]
        return np.stack([x, y], -1)

    p = xy(a[..., 1:3])
    a[..., 11:13] = p
    a[..., 14:16] = xy(a[..., 14:16])
    reject = (
        ~np.isfinite(p[..., 0])
        | (p[..., 0] < 43)
        | (p[..., 0] > 97)
        | (p[..., 1] < -3)
        | (p[..., 1] > 53)
    )
    a[..., 0] = np.where(reject, np.nan, a[..., 0])
    return a


def initialize(a, ts, legacy=False):
    # Multiple weighted identity hypotheses, with high-confidence sightings near zero favored.
    n = len(a)
    r = np.arange(n)[:, None]
    slot = np.arange(10)
    v = np.nan_to_num(a)
    score = v[:, :, :, 3:8]
    if legacy:
        w = np.exp(28 * (score - score.max(-1, keepdims=True)))
        score = w / w.sum(-1, keepdims=True)
    q = np.where(a[:, :, :, 0, None] == slot // 5, score[..., slot % 5], 0)
    best = q.argmax(2)
    ii = np.arange(len(ts))[None, :, None]
    weight = np.take_along_axis(q, best[:, :, None, :], axis=2).squeeze(2)
    xy = v[r[:, None], ii, best, 11:13]
    ok = weight > 0.6
    near = np.zeros_like(weight)
    for k in range(len(ts)):
        jump = norm(xy - xy[:, k : k + 1])
        near[:, k] = (ok * (jump < (1.5 + 16 * abs(ts - ts[k])[:, None] / 50))).sum(1)
    val = weight + np.minimum(near, 4) * 0.16 - np.abs(ts)[None, :, None] / 80.0
    idx = np.where(ok, val, -10).argmax(1)
    seen = ok.any(1)
    b = np.where(seen[..., None], xy[r, idx, slot], np.array([72.0, 25.0]))
    ball = a[:, np.abs(ts).argsort(), 0, 14:16]
    exists = np.isfinite(ball[..., 0])
    ball0 = ball[np.arange(n), exists.argmax(1)]
    b = np.concatenate(
        [b, np.where(exists.any(1)[:, None], ball0, [72.0, 25.0])[:, None]], 1
    )
    return (
        b.astype("f"),
        seen,
        weight[r, idx, slot],
        np.where(seen, np.abs(ts[idx]) / 50, np.inf),
    )


def evidence(a, ts, flow=True, appearance=True):
    # one-to-one global slot competition, forward and reverse temporal support
    n = len(a)
    slots = np.arange(10)
    r = np.arange(n)[:, None]
    T = len(ts)
    result = np.full((n, T, 11, 2), np.nan, "f")
    result[:, :, 10] = a[:, :, 0, 14:16]
    conf = np.zeros((n, T, 10), "f")
    for j in range(T):
        item = a[:, j]
        v = np.nan_to_num(item)
        prior = v[..., 3:8]
        prob = prior[..., slots % 5] * (item[..., 0, None] == slots // 5)
        score = np.log(prob + 0.005) * 1.5
        for adj in (j - 1, j + 1):
            if adj < 0 or adj >= T:
                continue
            other = a[:, adj]
            z = np.nan_to_num(other)
            delta = norm(v[:, :, None, 11:13] - z[:, None, :, 11:13])
            sim = -0.5 * (delta / (0.65 + 11 * abs(ts[j] - ts[adj]) / 50)) ** 2
            if appearance:
                sim -= np.minimum(
                    2, norm(v[:, :, None, 8:11] - z[:, None, :, 8:11]) ** 2 * 2
                )
            if flow and abs(ts[j] - ts[adj]) == 2:
                u = item[:, :, None, 16:18] if adj < j else item[:, :, None, 1:3]
                w = other[:, None, :, 1:3] if adj < j else other[:, None, :, 16:18]
                sim += np.nan_to_num(2 * np.exp(-norm(u - w) ** 2 / 35))
            kernel = np.exp(sim.clip(-30, 2)) * (
                item[:, :, None, 0] == other[:, None, :, 0]
            )
            msg = kernel @ (z[..., 3:8])
            score += np.log1p(6 * msg[..., slots % 5])
        score = np.where(prob > 0, score, -100)
        post = np.exp(score - score.max(2, keepdims=True)) * (prob > 0)
        post /= post.sum(2, keepdims=True).clip(0.01)
        post /= post.sum(1, keepdims=True).clip(1)
        idx = post.argmax(1)
        c = post[r, idx, slots]
        yes = (c > 0.72) & (prob[r, idx, slots] > 0.30)
        result[:, j, :10] = np.where(yes[..., None], v[r, idx, 11:13], np.nan)
        conf[:, j] = yes * c
    return result, conf


def repair(x, ts):
    # Bounded velocity graph: drop a disconnected node when adjacent names agree across it.
    y = x.copy()
    n, T, k, _ = x.shape
    for _ in range(2):
        ok = np.isfinite(y[..., 0])
        ix = np.arange(T)[None, :, None]
        lo = np.maximum.accumulate(np.where(ok, ix, 0), 1)
        hi = np.minimum.accumulate(np.where(ok, ix, T - 1)[:, ::-1], 1)[:, ::-1]
        l = lo[:, :-2]
        h = hi[:, 2:]
        left = np.take_along_axis(y, l[..., None], 1)
        right = np.take_along_axis(y, h[..., None], 1)
        prior = ts[1:-1][None, :, None] - ts[l]
        after = ts[h] - ts[1:-1][None, :, None]
        bad = (norm(y[:, 1:-1] - left) > 1.35 + 0.4 * prior) & (
            norm(y[:, 1:-1] - right) > 1.35 + 0.4 * after
        )
        y[:, 1:-1] = np.where(bad[..., None], np.nan, y[:, 1:-1])
    return y


def convert_v27(a, h):
    # V27 context27 backward layout, mapping each pixel track to feet
    row = {"boxes": []}
    state = {"H": None}
    seq = {"p": []}
    if not np.isfinite(h).all():
        return row, state, seq
    state["H"] = H(h).tolist()
    for obs in a:
        if not np.isfinite(obs[0]):
            continue
        x, y = map(float, obs[1:3])
        q = float(obs[13])
        row["boxes"].append([5, x, y, 16, 33, q])
        id = int(obs[0] * 5 + obs[3:8].argmax())
        seq["p"].append([id, 5, *warp(H(h), np.array([[x, y]]))[0].tolist()])
    return row, state, seq
