from diffuse import *


def observed(x, j, level, seed=700):
    # apply only after removing permanently absent targets
    r = t.arange(len(x))
    hidden = masks(x, j, 1)
    y = x.masked_fill(hidden[..., None], 0)
    if not level:
        return y, hidden
    gen = t.Generator().manual_seed(seed)

    def rnd(*shape):
        return t.randn(len(x), *shape, generator=gen)

    drift = rnd(40, 1, 2).cumsum(1) * 0.06
    e = rnd(40, 11, 2)
    for i in range(1, 40):
        e[:, i] = 0.72 * e[:, i - 1] + 0.69 * e[:, i]
    # shared one-tick jitter, occasional stale sample, offset ball
    idx = t.arange(40)[None] - (rnd(40) > 2 - 0.35 * level).long()
    y = y[r[:, None], idx.clamp_min(0)] + level * (0.30 * e + drift)
    y[:, :, 10] += level * 0.6 * rnd(40, 2)
    missing = hidden.clone()
    for k in range(level):
        u = (j + 1 + k) % 10
        v = (j + 3 + k) % 10
        cut = t.randint(4, 30, (len(x),), generator=gen)
        for lag in range(2 + level):
            missing[r, cut + lag, u] = True
        y[r, cut, v] += rnd(2) * 9
        a = (j // 5) * 5 + (j + 1) % 5
        b = (j // 5) * 5 + (j + 2) % 5
        for lag in range(level + 2):
            tick = (cut + lag + 6).clamp_max(39)
            y[r, tick, a], y[r, tick, b] = y[r, tick, b], y[r, tick, a]
    return y.masked_fill(missing[..., None], 0), missing


def clean(y, m):
    # Bridge video glitches from nearest sound observations. Ball handled separately.
    median = t.stack([shift(y, k) for k in (-1, 0, 1)]).median(0).values
    bad = ((y - median).norm(dim=-1) > 4.5) & ~m
    bad[:, :, 10] = False
    mask = m | bad
    z = anchor14(y.masked_fill(mask[..., None], 0), mask)
    z = 0.25 * shift(z, -1) + 0.5 * z + 0.25 * shift(z, 1)
    return z.masked_fill(m.all(1)[:, None, :, None], 0)


def memory(hist, j, k):
    # per player short local smoothing followed by a shared team translation estimate
    r = t.arange(len(j))
    past = hist[:, -k:]
    smooth = (
        0.5 * past
        + 0.25 * past[:, :, t.arange(40).sub(1).clamp_min(0)]
        + 0.25 * past[:, :, t.arange(40).add(1).clamp_max(39)]
    )
    w = t.arange(1, k + 1).float()
    prior = (smooth * w[None, :, None, None, None]).sum(1) / w.sum()
    return prior


def remember(hist, y, j, k):
    p = memory(hist, j, k)
    select = (j[:, None] // 5 == t.arange(11) // 5) & (j[:, None] != t.arange(11))
    diff = ((y - p) * select[:, None, :, None]).sum(2) / 4
    return at(p, j) + 0.25 * diff


def clip(q):
    p = [q[:, 0].clamp_min(0)]
    for v in q.unbind(1)[1:]:
        delta = v - p[-1]
        p.append(
            p[-1] + delta * (3.6 / delta.norm(dim=-1, keepdim=True).clamp_min(3.6))
        )
    return t.minimum(t.stack(p, 1).clamp_min(0), t.tensor([94.0, 50.0]))


@t.no_grad()
def refpred(y, j, tag):
    ps = []
    for s in seeds:
        net = Temporal()
        net.load_state_dict(t.load(T / f"{tag}{s}.pt"))

        def f(x):
            return t.cat(
                [net(*design(x[h], j[h])) for h in t.arange(len(y)).split(200)]
            )

        ps.append(0.5 * (f(y) + flip(f(flip(y)))))
    return t.stack(ps).mean(0)
