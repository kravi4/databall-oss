from common import *

norm = lambda x: np.linalg.norm(x, axis=-1)


def cap(x, limit):
    return x * np.minimum(1, limit / norm(x).clip(0.00001))[..., None]


def memory(a, camera):
    # two directional, per-shot prototypes. Keep raw evidence separate.
    raw = np.nan_to_num(a[..., 3:8])
    ap = np.nan_to_num(a[..., 8:11])
    team = a[..., 0]
    xy = a[..., 11:13]
    valid = np.isfinite(team)
    jumps = abs(np.diff(camera[..., :6], axis=1)) @ np.array([0, 0.65, 0.75, 0, 0, 1])
    segment = np.cumsum(np.c_[np.zeros(len(a)), jumps > 0.136], 1)
    weight = np.maximum(raw - 0.80, 0)

    def bank(sign):
        mu = np.zeros((len(a), 10, 3))
        count = np.zeros(mu.shape[:2])
        penalty = np.zeros_like(raw)
        for j in range(a.shape[1])[::sign]:
            if 0 <= j - sign < a.shape[1]:
                reset = segment[:, j] != segment[:, j - sign]
                count[reset] = 0
                mu[reset] = 0
            tm = team[:, j, :, None] == np.arange(10) // 5
            err = ((ap[:, j, :, None] - mu[:, None]) ** 2).mean(-1)
            adj = np.where(
                tm, np.minimum(1, err * 4) * count[:, None] / (count[:, None] + 1), 0
            )
            penalty[:, j] = adj[:, :, :5] + adj[:, :, 5:]
            w = weight[:, j]
            obs = tm * w[..., np.arange(10) % 5]
            mass = obs.sum(1)
            mu += (obs.swapaxes(1, 2) @ ap[:, j] - mass[..., None] * mu) / (
                mass + count + 0.00001
            )[..., None]
            count = np.minimum(3, count * 0.985 + mass)
        return penalty

    penalty = np.minimum(bank(1), bank(-1))
    vote = raw * np.exp(-penalty)
    total = vote.copy()
    den = np.ones_like(raw[..., :1])
    # offline, no propagation of model decisions into the vote bank
    for gap in [1, 2, 4, 7, 11, 16]:
        same = (team[:, gap:, :, None] == team[:, :-gap, None, :]) & (
            segment[:, gap:, None, None] == segment[:, :-gap, None, None]
        )
        d = xy[:, gap:, :, None] - xy[:, :-gap, None, :]
        w = (
            np.exp(-np.nan_to_num((d * d).sum(-1), nan=1e3) / (1 + 0.21 * gap) ** 2)
            * same
        )
        for l, r, t in [
            (slice(gap, None), slice(None, -gap), w),
            (slice(None, -gap), slice(gap, None), w.swapaxes(2, 3)),
        ]:
            total[:, l] += t @ vote[:, r]
            den[:, l] += t.sum(-1, keepdims=True)
    post = total / den
    high = post.max(-1, keepdims=True)
    prob = post / (post.sum(-1, keepdims=True) + 0.06)
    prob *= np.minimum(1, high / 0.36)
    # make each box compete for only its most supported name
    v = a.copy()
    v[..., 3:8] = prob
    prop = old.proposals(v, prob)
    x, w = old.gather(prop, old.viterbi(*prop), 201)
    # require temporal corroboration on either side of an observation
    support = np.zeros_like(w)
    for j in [1, 2, 3, 5, 8, 12]:
        close = norm(x[:, j:] - x[:, :-j]) < 1 + 0.65 * j
        support[:, j:] += close
        support[:, :-j] += close
    drop = (support < 2) | ((support < 4) & (w < 0.72))
    x[drop] = np.nan
    w[drop] = 0
    return x, w


def joint(base, hyp, width, ball):
    # Candidate control via conditional motion scenarios and tail-sensitive risk
    idx = np.arange(40)
    nearby = np.stack([base[:, (idx + j).clip(0, 39)] for j in [-2, -1, 0, 1, 2]])
    center = np.median(nearby, axis=0)
    motion = np.diff(center, axis=1, prepend=center[:, :1])
    team = np.repeat(motion.reshape(*motion.shape[:2], 2, 5, 2).mean(3), 5, axis=2)
    opp = np.concatenate([center[:, :, 5:], center[:, :, :5]], 2)
    d = norm(center[:, :, :, None] - opp.reshape(*opp.shape[:2], 2, 5, 2).repeat(5, 2))
    kernel = np.exp(-d / 4)
    rep = opp.reshape(*opp.shape[:2], 2, 5, 2).repeat(5, 2)
    cover = (kernel[..., None] * rep).sum(-2) / kernel.sum(-1)[..., None].clip(0.001)
    ball = np.where(np.isfinite(ball), ball, [72, 25])
    prior = (
        0.45 * cap(cover - center, 3)
        + 0.45 * cap(team, 2)
        + 0.10 * cap(ball[:, :, None] - center, 3)
    )
    uncertainty = np.minimum(1, width / 3)
    anchor = center + 0.32 * prior * uncertainty[..., None]
    v = base.copy()
    # local Huber attraction and projected velocity penalties
    for j in range(5):
        a = v[:, (idx - 1).clip(0)]
        b = v[:, (idx + 1).clip(max=39)]
        v += 0.22 * cap(base - v, 1) + 0.25 * cap(anchor - v, 2)
        for other in [a, b]:
            q = other - v
            v += 0.28 * (q - cap(q, 3.45))
    branches = np.concatenate(
        [
            v[None],
            v[None] + cap(hyp - base, 3.5) + uncertainty[None, ..., None] * prior[None],
        ],
        0,
    )
    branches = branches.clip([47, 0], [94, 50])
    wt = np.array([0.42, 0.24, 0.14, 0.1, 0.1])
    estimate = np.einsum("i,ibtnd->btnd", wt, branches)
    # soft minimax location across scenarios and local historical support
    for _ in range(3):
        err = norm(branches - estimate)
        cost = err**2 + 2 * np.maximum(err - 3, 0) ** 2 + 3 / (1 + np.exp(5 - err))
        tail = np.quantile(err, 0.9, axis=(2, 3), keepdims=True)
        w = wt[:, None, None, None] * (
            1 + np.minimum(cost / 20, 2) + 0.35 * (err > tail)
        )
        estimate = (branches * w[..., None]).sum(0) / w.sum(0)[..., None]
    return estimate, branches
