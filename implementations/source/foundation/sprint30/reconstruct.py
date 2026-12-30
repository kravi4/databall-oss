from prior import *
from geometry import project
import time

sys.path.insert(0, "../sprint29")
import model as old
from model import norm, slots

coef = np.array(json.load(open("evidence/prior.json"))["coef"])


def smooth(m):
    # Causal gain control with cut resets. Track standardized camera coefficients.
    out = np.empty_like(m)
    prev = np.tile([1.14, 0, 0, 0, 2.64, 0.08, 0, 0, -0.01], (len(m), 1))
    for j in range(m.shape[1]):
        a = m[:, j, :9]
        support = m[:, j, 9]
        ok = (
            (support > 96)
            & (abs(a[:, 0] - 1.16) < 0.36)
            & (abs(a[:, 4] - 2.66) < 1.18)
            & (abs(a[:, 7]) < 0.6)
            & (abs(a[:, 2]) < 0.4)
        )
        change = norm((a - prev) * [1, 0.2, 1, 0.25, 0.36, 1, 0.45, 0.33, 0.6])
        cut = (abs(a[:, 5] - prev[:, 5]) > 0.072) | (abs(a[:, 1] - prev[:, 1]) > 0.118)
        w = np.where(cut, 0.92, np.where(change < 0.095, 0.54, 0.28))
        w = np.where(support < 139, 0.18, w)
        if j == 0:
            w[:] = 1.0
        prev = np.where(ok[:, None], prev + w[:, None] * (a - prev), prev)
        out[:, j, :9] = prev
        out[:, j, 9] = ok
    return out


def observations(raw, v, h, use):
    if not use:
        # original causal camera, no future lookahead
        return old.map_pixels(raw, old.stabilize(v, times, "forward"))
    a = raw.copy()
    xy = project(h, a[..., 1:3])
    a[..., 11:13] = xy
    a[..., 0] = np.where(
        (xy[..., 0] > 44) & (xy[..., 0] < 96) & (xy[..., 1] > -2) & (xy[..., 1] < 52),
        a[..., 0],
        np.nan,
    )
    return a


def cues(a):
    # directed appearance and motion propagation, full history prototypes per name
    v = np.nan_to_num(a)
    q = v[..., 3:8]
    n, T, K = q.shape[:3]
    mean = np.zeros((n, 10, 3), "f")
    mass = np.zeros((n, 10), "f")
    post = np.zeros_like(q)
    r = np.arange(n)[:, None]
    for j in range(T):
        x = v[:, j]
        team = a[:, j, :, 0]
        b = q[:, j]
        logits = np.log(b + 0.006)
        ap = x[:, :, 8:11]
        similar = ((ap[:, :, None] - mean[:, None]) ** 2).mean(-1)
        base = np.where(
            team[..., None] == slots // 5,
            (mass[:, None] / (mass[:, None] + 4)) * np.minimum(1.4, similar * 5),
            0,
        )
        logits -= base[:, :, :5] + base[:, :, 5:]
        if j:
            d = ((x[:, :, None, 11:13] - v[:, None, j - 1, :, 11:13]) ** 2).sum(-1)
            flow = ((x[:, :, None, 16:] - v[:, None, j - 1, :, 1:3]) ** 2).sum(-1)
            k = (
                np.exp(-d / 1.25)
                * (1 + 0.45 * np.exp(-flow / 24))
                * (team[..., None] == a[:, None, j - 1, :, 0])
            )
            w = (k @ post[:, j - 1]) / k.sum(-1, keepdims=True).clip(0.6)
            logits += 1.75 * np.log1p(6 * w)
        prob = np.exp(logits - logits.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        prob *= x[..., 13, None].clip(0, 1)
        post[:, j] = prob
        learn = (team[..., None] == slots // 5) * np.maximum(
            prob[..., slots % 5] - 0.78, 0
        )
        weight = learn.sum(1)
        mean += (learn.swapaxes(1, 2) @ ap - weight[..., None] * mean) / (
            weight + mass + 0.001
        )[..., None]
        mass = np.minimum(mass * 0.996 + weight, 12)
    return post


def proposals(a, post):
    # each proposal partitions the visible boxes among names without replacement
    raw = np.nan_to_num(a[..., 3:8])
    alt = []
    for probs, threshold in [
        (post, 0.53),
        (raw, 0.65),
        (0.56 * post + 0.44 * raw, 0.81),
    ]:
        ids = a[..., 0] * 5 + probs.argmax(-1)
        vote = np.where(ids[..., None] == slots, probs.max(-1, keepdims=True), 0)
        j = vote.argmax(2)
        strength = vote.max(2)
        xy = np.take_along_axis(a[..., 11:13], j[..., None], 2)
        sign = np.where(strength > threshold, strength, 0)
        alt.append((np.where(sign[..., None] > 0, xy, np.nan), sign))
    xy, w = map(lambda z: np.stack(z, 2), zip(*alt))
    return xy, w


def viterbi(x, w):
    # exact min-cost path in a trellis of whole-frame injective proposals
    n, T, S, K = w.shape
    cost = np.where(w > 0, 1 - w, 0.48).sum(-1)
    prev = np.zeros((n, T, S), np.int8)
    for j in range(1, T):
        d = norm(x[:, j - 1, :, None] - x[:, j, None])
        trans = np.where(
            np.isfinite(d), np.minimum(3, (np.nan_to_num(d) / 1.38) ** 2), 0.16
        ).sum(-1)
        z = cost[:, j - 1, :, None] + trans
        prev[:, j] = z.argmin(1)
        cost[:, j] += z.min(1)
    return cost.argmin(2), prev


def trace(dp, look):
    end, prev = dp
    n, T = end.shape
    ix = np.arange(T)
    goal = np.minimum(ix + look, T - 1)
    val = end[:, goal].copy()
    for step in range(min(look, T - 1)):
        j = goal - step
        ok = j > ix
        val[:, ok] = prev[np.arange(n)[:, None], j[ok], val[:, ok]]
    return val


def gather(prop, dp, look):
    x, w = prop
    n, T = x.shape[:2]
    ix = trace(dp, look) if dp is not None else np.zeros((n, T), int)
    sel = (np.arange(n)[:, None], np.arange(T)[None], ix)
    y = x[sel].copy()
    conf = w[sel].copy()
    # remove isolated tracklet jumps using already committed history
    for j in [2, 5, 10]:
        far = norm(y[:, j:] - y[:, :-j]) > 2 + 0.75 * j
        if j == 2:
            reject = np.zeros_like(conf, dtype=int)
        reject[:, j:] += far
    bad = (reject >= 2) & (conf < 0.91)
    y[bad] = np.nan
    conf[bad] = 0
    return y, conf


def bridge(x, w, limit, gate, prob):
    # For each target, bracketed and forward-only inference use identical rules.
    T = x.shape[1]
    t = grid[None, :, None] / 2
    end = np.minimum(np.floor(t + limit).astype(int), T - 1)
    ok = w > 0
    # Suppress isolated sightings by checking preceding support only
    support = np.zeros_like(w)
    for d in (1, 2, 4, 7):
        support[:, d:] += norm(x[:, d:] - x[:, :-d]) < (0.72 + 0.72 * d)
    reliable = ok & ((support >= 1) | ((w > 0.92) & (np.arange(T)[None, :, None] < 2)))
    idx = np.arange(T)[None, :, None]
    last = np.maximum.accumulate(np.where(reliable, idx, -1), 1)
    nxt = np.minimum.accumulate(np.where(reliable, idx, T)[:, ::-1], 1)[:, ::-1]

    def pos(k):
        return np.take_along_axis(x, k.clip(0, T - 1)[..., None], 1)

    l = last[:, grid // 2]
    r = nxt[:, grid // 2 + 1]
    left = l >= 0
    right = r <= end
    A = np.where(left[..., None], pos(l), [72.0, 25.0])
    B = np.where(right[..., None], pos(r), A)
    pl = np.take_along_axis(last, (l - 4).clip(0, T - 1), 1)
    pr = np.take_along_axis(nxt, (r + 4).clip(0, T - 1), 1)

    def velocity(d, dt, valid):
        v = np.where(valid[..., None], d / dt.clip(1)[..., None], 0)
        return v * np.minimum(1, 0.72 / norm(v).clip(0.001))[..., None]

    vl = velocity(A - pos(pl), l - pl, left & (pl >= 0))
    vr = velocity(pos(pr) - B, pr - r, right & (pr <= end) & (pr > r))
    forward = A + vl * np.minimum(t - l, 8)[..., None]
    backward = B - vr * np.minimum(r - t, 8)[..., None]
    weight = ((t - l) / (r - l).clip(1)).clip(0, 1)
    interp = A + (B - A) * weight[..., None]
    linear = np.where(left[..., None], interp, B)
    if gate:
        conf = np.take_along_axis(w, r.clip(0, T - 1), 1)
        preference = feats(conf, r - t, norm(B - [72, 25]), norm(5 * vr)) @ coef
        revise = ~left & right & (preference > 0) & (r - t > 1)
        linear = np.where(revise[..., None], backward, linear)
    # Blend endpoint velocities and constrain the departure from the bridge
    alt = np.where(
        (left & right)[..., None],
        forward + (backward - forward) * weight[..., None],
        np.where(left[..., None], forward, linear),
    )
    length = np.where(
        left & right, r - l, np.where(left, t - l, np.where(right, r - t, 40))
    )
    width = np.minimum(7, 0.21 + 0.18 * length)
    shift = (alt - linear) * np.minimum(1, width / norm(alt - linear).clip(0.001))[
        ..., None
    ]
    orth = np.stack([-shift[..., 1], shift[..., 0]], -1) * 0.33
    sideways = np.stack([np.ones_like(width), np.sin(t * 0.16 + np.arange(10))+0*width], -1)
    orth += width[..., None] * 0.68 * sideways
    hypotheses = np.stack(
        [
            linear,
            linear + shift,
            linear + 0.5 * shift + orth,
            linear + 0.5 * shift - orth,
        ],
        0,
    ).clip([47, 0], [94, 50])
    return (
        (
            np.einsum("a,abijk->bijk", [0.45, 0.25, 0.15, 0.15], hypotheses)
            if prob
            else hypotheses[0]
        ),
        hypotheses,
        width,
    )
