from panel import R, D, times as ts, grid, np, Path, json, sys, os

sys.path.insert(0, "../sprint27")
from recover import (
    stabilize,
    map_pixels,
    track,
    refine,
    repair,
    evidence,
    initialize,
    decode,
    loadnets,
    fill,
    pair,
    norm,
)
from learn import t
import time, warnings

t.set_num_threads(1)
LUT = np.array(json.loads(Path("evidence/confidence.json").read_text()), "f")
slots = np.arange(10)


def confidence(a):
    v = np.nan_to_num(a)
    return LUT[
        (v[..., 3:8].max(-1) * 10).astype(int).clip(0, 9) * 5
        + (v[..., 13] * 5).astype(int).clip(0, 4)
    ]


def centered(h):
    x = h.copy()
    x[..., 2] += x[..., 0] * 72
    return x


def camera(v, f, A, B):
    h = stabilize(v, ts)
    if not A and not B:
        return h
    a = centered(f[..., :3] if A else h)
    valid = (
        (abs(a[..., 0] - 10.4) < 2.99)
        & (abs(a[..., 1]) < 1.8)
        & (abs(a[..., 2] - 252) < 139)
    )
    if A:
        valid &= f[..., 3] > 23
    a = np.where(valid[..., None], a, np.nan)
    # robust neighboring anchors, reject isolated line aliases
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(
            np.lib.stride_tricks.sliding_window_view(
                np.pad(a, ((0, 0), (3, 3), (0, 0)), mode="edge"), 7, axis=1
            ),
            axis=-1,
        )
    ok = valid & (((abs(a - med) < [0.72, 0.65, 18]) | ~np.isfinite(med)).all(2))
    if not B:
        x = np.where(ok[..., None], a, centered(h))
    else:
        x = np.zeros_like(a)
        for j in range(len(a)):
            q = np.where(ok[j])[0]
            if not len(q):
                x[j] = centered(h[j])
                continue
            for l in range(3):
                x[j, :, l] = np.interp(ts, ts[q], a[j, q, l])
        # LK shift and reset on large pan or shear. Trust anchors most when support is high.
        d = np.diff(x, axis=1)
        cut = (abs(d[..., 2]) > 12) | (abs(d[..., 1]) > 0.4)
        w = np.where(cut, 0, np.where(ok[:, 1:] & ok[:, :-1], 0.19, 0.38))
        correction = d.copy()
        correction[..., 2] -= f[:, 1:, 4].clip(-9, 9) * 1.05
        correction *= w[..., None]
        x[:, 1:] -= correction
        x[:, :-1] += correction
    x[..., 2] -= x[..., 0] * 72
    return x


def memory(a):
    # edge between adjacent same-team crops, using flow, appearance, geometry
    v = np.nan_to_num(a)
    y = a.copy()
    score = v[..., 3:8]
    out = score.copy()
    for start in range(0, len(v), 10):
        q = v[start : start + 10]
        u = a[start : start + 10]
        before = q[:, :-1, :, None]
        after = q[:, 1:, None, :]
        d = ((before[..., 11:13] - after[..., 11:13]) ** 2).sum(-1)
        app = ((before[..., 8:11] - after[..., 8:11]) ** 2).sum(-1)
        pix = ((before[..., 1:3] - after[..., 16:18]) ** 2).sum(-1)
        w = np.exp(-d / 0.94 - np.minimum(1, app * 0.7) + 0.65 * np.exp(-pix / 25)) * (
            u[:, :-1, :, None, 0] == u[:, 1:, None, :, 0]
        )
        w /= np.maximum(w.sum(3, keepdims=True), w.sum(2, keepdims=True)).clip(0.6)
        b = q[..., 3:8]
        z = b.copy()
        for _ in range(4):
            h = b.copy()
            h[:, 1:] += 0.64 * (w.swapaxes(2, 3) @ z[:, :-1])
            h[:, :-1] += 0.64 * (w @ z[:, 1:])
            z = h / h.sum(-1, keepdims=True).clip(1)
        out[start : start + 10] = z
    y[..., 3:8] = out
    return y


def anchors(a):
    # one winning detection per name, one name per crop
    q = np.nan_to_num(a[..., 3:8])
    k = a[..., 0] * 5 + q.argmax(-1)
    w = np.where(k[..., None] == slots, q.max(-1, keepdims=True), 0)
    ids = w.argmax(2)
    best = np.take_along_axis(a[..., 11:13], ids[..., None], 2)
    return best, w.max(2)


def support(b, c):
    count = np.zeros_like(c)
    for j in (1, 2, 3, 5, 8):
        near = norm(b[:, j:] - b[:, :-j]) < 0.75 + 0.66 * j
        count[:, j:] += near * (c[:, :-j] > 0.59)
        count[:, :-j] += near * (c[:, j:] > 0.59)
    return count


def start(b, c, count, init):
    # offline backcast from coherent player path, with closest visible opponent as a weak prior
    good = (c > 0.69) & (count >= 2)
    j = good.argmax(1)
    u = np.arange(len(b))[:, None]
    take = lambda k: b[u, k, slots]
    p = take(j)
    k = np.minimum(j + 5, len(ts) - 1)
    end = take(k)
    delta = np.nan_to_num(end - p)
    delta *= np.minimum(1, 3 / (norm(delta) + 1e-5))[..., None]
    x = p - delta * np.minimum(j[..., None] / 5, 1.35)
    opp = np.roll(init[:, :10], 5, axis=1)
    d = norm(opp[:, None] - x[:, :, None])
    rel = opp[u, d.argmin(2)]
    x += np.where(((d.min(2) < 4) & (j > 9))[..., None], 0.12 * (rel - x), 0)
    init[:, :10] = np.where(
        good.any(1)[..., None], x.clip([47, 0], [94, 50]), init[:, :10]
    )
    return init


def unique(q, b, c):
    # A reused coordinate within a team is retained by only its strongest name.
    for sl in [slice(0, 5), slice(5, 10)]:
        x = q[:, 1:, sl]
        score = np.where((x == b[:, 1:, sl]).all(-1), c[:, 1:, sl], 0)
        both = (x[:, :, :, None] == x[:, :, None, :]).all(-1)
        lose = (
            both
            & (
                (score[:, :, :, None] < score[:, :, None, :])
                | (
                    (score[:, :, :, None] == score[:, :, None, :])
                    & np.tril(np.ones((5, 5), bool), -1)
                )
            )
        ).any(3)
        x[lose] = np.nan
    return q


def refine_joint(path, b, c, n):
    # coordinate descent. Choose between track and competing named anchor, then solve for
    # shared camera translation with robust acceleration weights, keeping one pixel per player.
    q = path.copy()
    stable = (c > 0.70) & (n >= 2)
    delta = np.zeros_like(q[:, :, :1])
    logs = []
    for step in range(3):
        z = fill(q + delta, ts, ts)[0][:, :, :10]
        smooth = (np.roll(z, 1, 1) + np.roll(z, -1, 1)) * 0.5
        smooth[:, [0, -1]] = z[:, [0, -1]]
        err = norm(b - smooth)
        prior = norm(z - smooth)
        logit = (
            2.4 * (c - 0.55)
            + 0.55 * n
            - 0.72 * np.nan_to_num(err, nan=20).clip(0, 4)
            + prior.clip(0, 2)
        )
        prob = 1 / (1 + np.exp(-logit))
        keep = stable & ((prob > 0.66) | (n >= 5))
        q[:, 1:, :10] = np.where(keep[:, 1:, :, None], b[:, 1:], q[:, 1:, :10])
        unique(q, b, c)
        r = smooth - q[:, :, :10]
        w = (np.isfinite(r[..., 0]) / (1 + (norm(np.nan_to_num(r)) / 0.52) ** 2))[
            ..., None
        ]
        nxt = (w * np.nan_to_num(r)).sum(2, keepdims=True) / (
            3 + w.sum(2, keepdims=True)
        )
        logs.append(norm(nxt - delta).mean())
        delta = 0.75 * nxt + 0.25 * delta
    return repair(q + delta, ts), logs


def infer(raw, v, f, nets, arms):
    out = {}
    meta = {}
    cameras = {}
    cache = {}
    for tag in arms:
        now = time.process_time()
        flags = "" if tag in ["integrated", "hybrid", "live"] else tag
        A, B, C, J, E, F = [k in flags for k in "ABCDEF"]
        key = (A, B, C, E, tag == "live")
        if key not in cache:
            h = camera(v, f, A, B)
            if tag == "live":
                h = stabilize(v, ts, "forward")
            a = map_pixels(raw, h)
            if E:
                rel = confidence(a)
                a[..., 3:8] *= np.where(rel < 0.6, 0.25, np.minimum(1.09, rel / 0.91))[
                    ..., None
                ]
            if C:
                a = memory(a)
            b, c = anchors(a)
            n = support(b, c)
            cache[key] = a, b, c, n
            if tag == "live":
                cache.pop(key)
            if tag in ["A", "B", "AB", "hybrid", "integrated"]:
                cameras[tag] = h
        else:
            a, b, c, n = cache[key]
        init = initialize(a[:, :26], ts[:26])[0]
        if F:
            init = start(b, c, n, init)
        if tag == "integrated":
            q = evidence(a, ts)[0]
            q[:, 0] = init
            q = repair(q, ts)
        elif tag == "live":
            init = initialize(a[:, :1], ts[:1])[0]
            q = track(a, init, ts)[0]
        else:
            q = track(a, init, ts)[0]
            if E:
                take = (c > 0.81) & (n >= 3)
                q[:, 1:, :10] = np.where(take[:, 1:, :, None], b[:, 1:], q[:, 1:, :10])
            if C or E:
                unique(q, b, c)
            if J:
                q, meta[tag + "_steps"] = refine_joint(q, b, c, n)
            else:
                q = refine(q, ts, 3)
        pred = decode(q, ts, [], 0)[0] if tag == "live" else decode(q, ts, nets)[0]
        assert np.isfinite(pred).all(), tag
        out[tag] = pred.astype("f")
        meta[tag] = time.process_time() - now
    return out, meta, cameras
