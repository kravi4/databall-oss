"""Offline geometric and appearance modules. No score keys or labels."""

from recover33 import *
from camera import features as geom

T = Path(os.environ["D33"])


def forward(x, w):
    z = ((x.astype("f") - w[0]) / w[1]).clip(-5, 5)
    for j in (4, 6, 8):
        z = cv.gemm(z, w[j], 1, None, 0, flags=cv.GEMM_2_T) + w[j + 1]
        if j < 8:
            z = np.maximum(z, 0)
    return z * w[3] + w[2]


def lens(f, p, w):
    # Alternative nine-dimensional projective model trained on T. The focal
    # information is an effective scale, with no unique physical intrinsics.
    x = geom(f, p)
    y = forward(x, w)
    ok = np.isfinite(f["raw"]).all(-1).sum(1) > 15
    lane = np.stack(
        [f["key"][:, :45], np.broadcast_to(np.arange(91, 181, 2), (201, 45))], 2
    )

    # Hold out stripe residual as a separate test of the two hypotheses.
    def residual(h):
        q = geo.project(h[None], lane[None])[0]
        good = np.isfinite(q).all(-1) & (q[..., 1] >= 16) & (q[..., 1] <= 34)
        return np.where(good, np.minimum(abs(q[..., 0] - 75), 4), 0).sum(1) / good.sum(
            1
        ).clip(1)

    r0 = residual(p)
    r1 = residual(y)
    weight = np.clip(0.78 + 0.4 * (r0 - r1), 0.2, 0.97)
    h = y * weight[:, None] + p[:, :9] * (1 - weight[:, None])
    # Two-sided robust fitting over local shots. Infer scale/pose on blank
    # opening frames only from the subsequent run with geometric support.
    if not ok.any():
        return p, p, p, np.zeros(201, bool)
    valid = np.flatnonzero(ok)
    h[~ok] = np.stack([np.interp(np.flatnonzero(~ok), valid, a[valid]) for a in h.T], 1)
    idx = np.arange(201)
    left = h[(idx - 2).clip(0)]
    right = h[(idx + 2).clip(max=200)]
    change = abs(right - left)
    score = np.maximum(change[:, 1] / 0.084, change[:, 5] / 0.112)
    candidates = (score > 1) & ok
    cuts = np.zeros(201, bool)
    for j in np.flatnonzero(candidates)[np.argsort(-score[candidates])]:
        if j < 3 or j > 197 or cuts[j - 9 if j >= 9 else 0 : j + 10].any():
            continue
        k = np.arange(j - 1, j + 3)
        jump = abs(h[k] - h[k - 1])
        cuts[k[np.argmax(jump[:, 1] + jump[:, 5])]] = True
    segment = cuts.cumsum()
    ids = (idx[:, None] + np.arange(-4, 5)).clip(0, 200)
    kernels = (
        (5 - abs(np.arange(-4, 5)))[None, :]
        * (segment[ids] == segment[:, None])
        * ok[ids]
    )
    err = norm((h[ids] - h[:, None]) * [1, 1, 1, 0.4, 0.3, 1, 1, 1, 1])
    kernels = kernels / (1 + (err / 0.095) ** 2)
    den = kernels.sum(1)
    smoothed = np.where(
        den[:, None] > 0,
        (kernels[..., None] * h[ids]).sum(1) / den.clip(1e-6)[:, None],
        h,
    )
    # Opening initialization uses a robust local trend. Limit extrapolation
    # to three frames since an invisible pan is unidentifiable.
    a = valid[0]
    end = min(201, a + 9)
    vel = np.median(np.diff(smoothed[a:end], axis=0), 0) if end > a + 2 else 0
    smoothed[:a] = smoothed[a] + np.maximum(idx[:a, None] - a, -3) * vel
    final = np.c_[smoothed, p[:, 9]]
    start = idx < max(a + 6, 13)
    return (
        np.where(start[:, None], final, p),
        np.where(start[:, None], p, final),
        final,
        cuts,
    )


def read34(a, crops, digit, w):
    x = a.copy()
    valid = np.isfinite(a[..., 0])
    out = forward(crops[valid].reshape(-1, 400), w)
    z = out[:, :6]
    z = np.exp((z - z.max(1, keepdims=True)) / 1.10)
    prob = z / z.sum(1, keepdims=True)
    updated = digit.copy()
    updated[valid] = 0.76 * prob + 0.24 * digit[valid]
    x[..., 1:3][valid] += 0.85 * out[:, 6:].clip(-2, 2)
    return x, updated


def paths(a, d, h):
    v = old.observations(a, None, h, True)
    # Consensus across time with team/appearance kernel. Independent
    # digit votes split overlapping candidates. Unresolved names abstain.
    raw = np.nan_to_num(v[..., 3:8])
    scores = (0.87 * d[..., :5] + 0.13 * raw) * np.isfinite(v[..., 0, None])
    mid = pooled(v, scores)
    obs = choose(v, 0.26 * scores + 0.74 * mid, 0.60)
    ball = geo.project(h, a[:, :, :1, 14:16])[:, grid // 2, 0]
    quick = recover(obs, ball)
    rawx, c = choose(v, 0.26 * scores + 0.74 * mid, 0.58)
    x, w = link(rawx, c)
    modes, gap, near, edge = bridges(x, w, quick)
    z = dict(modes=modes, gap=gap, near=near, edge=edge)
    path, sd, _, _ = mixture(z, quick, [0.85, 0.35])
    return path, sd, z, quick, x, w


def revise(pack, prior):
    # Posterior over completed opponent-coupled bridges. Compare the
    # forward/backward anchor chain to the frozen reassignment proposal.
    p, s, z, quick, x, w = pack
    line, curve, relation = z["modes"]
    # Prefer tracks with small second differences and endpoint support.
    b = np.stack([p, curve, line, relation, quick, prior])
    k = np.arange(40)
    residual = norm(b[:, :, k.clip(1) - 1] - 2 * b + b[:, :, (k + 1).clip(max=39)])
    mismatch = norm(b - line)
    cost = 0.36 * residual.clip(0, 9) + 0.14 * mismatch.clip(0, 8)
    # Path-level pair repulsion and distance to closest observed defender.
    near = norm(b[..., None, :] - p[None, :, :, None, :, :])
    same = slots[None, :] // 5 == slots[:, None] // 5
    d = np.where(same, 99, near).min(-1)
    collision = np.where((slots[:, None] != slots) & same, 99 - near, 0).max(-1)
    cost += 0.08 * np.maximum(collision - 98, 0) + 0.03 * np.minimum(d, 10)
    # Accumulate evidence on BOTH sides, including re-entry.
    loss = cost.copy()
    for offset in (1, 2, 3):
        loss += 0.33 * (
            cost[:, :, (k - offset).clip(0)] + cost[:, :, (k + offset).clip(max=39)]
        )
    weights = (
        np.exp(-loss)
        * np.array([0.40, 0.18, 0.10, 0.08, 0.11, 0.13])[:, None, None, None]
    )
    weights /= weights.sum(0)
    estimate = (weights[..., None] * b).sum(0)
    # Reopen entire named spans for discontinuities, retain reliable short segments.
    redo = (
        np.maximum(
            norm(np.diff(p, axis=1, prepend=p[:, :1])),
            norm(np.diff(p, axis=1, append=p[:, -1:])),
        )
        > 4
    )
    blend = np.where(redo, 0.95, np.where((z["gap"] >= 12) | z["edge"], 0.64, 0.16))
    out = p + blend[..., None] * (estimate - p)
    spread = np.sqrt((weights * norm(b - out) ** 2).sum(0))
    return out.astype("f"), np.sqrt(s**2 + 0.5 * spread**2)


def data(root, i):
    z = np.load(root / f"out{i}.npz")
    f = [dict(np.load(root / f"geo{j}.npz")) for j in range(i, i + 30)]
    g = [dict(np.load(root / f"p{j}.npz")) for j in range(i, i + 30)]
    a = np.stack([v["a"] for v in g])
    c = np.stack([v["crops"] for v in g])
    old33 = np.load(root / f"new{i}.npz")
    return f, a, c, z["digit"], z["camF"], old33["Full"], old33["radius"]


def segment(root, i):
    f, a, c, d, h, p, r = data(root, i)
    w = stack_weights("lens")
    init, reset, both, cuts = map(np.stack, zip(*(lens(q, m, w) for q, m in zip(f, h))))
    a2, d2 = read34(a, c, d, stack_weights("reader"))
    return a, d, h, p, r, init, reset, both, cuts, a2, d2
