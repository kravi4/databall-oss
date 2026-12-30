from learn23 import *


def models():
    ev = []
    gen = []
    for seed in seeds:
        m = Tactical()
        m.load_state_dict(t.load(Q / f"tactical{seed}.pt"))
        ev.append(m.eval())
        n, w = t.load(Q / f"gen{seed}.pt")
        g = Gen(n)
        g.load_state_dict(w)
        gen.append(g.eval())
    return ev, gen


def limit(x):
    v = x.copy()
    for i in range(1, 40):
        v[:, i] = v[:, i - 1] + cap(x[:, i] - v[:, i - 1], 3.13)
    return v.clip([0, 0], [94, 50])


def decode(r, anchor, flip):
    n, b = r.shape[:2]
    q = (
        anchor[:, None, None]
        + r.reshape(n, b, 8, 2, 2) * 20 * flip[:, None, None, None]
    )
    z = np.concatenate([np.broadcast_to(anchor[:, None, None], (n, b, 1, 2, 2)), q], 2)
    f = np.arange(40) % 5 / 5 + 0.2
    i = np.arange(40) // 5
    p = z[:, :, i] + (z[:, :, i + 1] - z[:, :, i]) * f[None, None, :, None, None]
    return limit(p.reshape(n * b, 40, 2, 2)).reshape(n, b, 40, 2, 2)


@t.no_grad()
def draw(gens, ctx, count, seed):
    c, anchor, flip = ctx
    rng = t.Generator().manual_seed(seed)
    f = []
    v = []
    for j, g in enumerate(gens):
        num = len(range(j, count, 3))
        if num == 0:
            continue
        cc = c.repeat_interleave(num, 0)
        noise = t.randn(len(cc), 32, generator=rng)
        if count == 3:
            noise.zero_()
        v.append(g.dec(t.cat([cc, noise[:, :12]], 1)).reshape(len(c), num, 32))
        for step in range(8):
            noise = (
                noise
                + g.field(t.cat([cc, noise, t.full((len(cc), 1), step / 8)], 1)) / 8
            )
        f.append(noise.reshape(len(c), num, 32))
    order = np.argsort(np.concatenate([np.arange(j, count, 3) for j in range(3)]))
    return [decode(t.cat(w, 1).numpy()[:, order], anchor, flip) for w in (v, f)]


def history(y, s, b, h):
    # infer persistent counterpart from support, weight recent prelude for roster changes
    other = (s[:, :1] < 5) * 5 + np.arange(5)

    def relation(z):
        a = take(z, s)
        q = take(z, other)
        return np.minimum(norm(a[:, :, :, None] - q[:, :, None]), 14).mean(1)

    rel = np.mean([relation(u) for u in h.transpose(1, 0, 2, 3, 4)], 0)
    rel = rel + 0.42 * relation(b)
    opp = take(y, other)
    rim = np.stack(
        [np.where(opp[..., 0].mean(2) > 47, 88.75, 5.25), np.full((len(s), 40), 25)], 2
    )
    q = opp + np.where(s[:, 0] < 5, -1, 1)[:, None, None, None] * cap(
        rim[:, :, None] - opp, 2.85
    )
    q[:, 1:] += np.where(s[:, 0] < 5, 0.4, -0.42)[:, None, None, None] * np.diff(
        opp, axis=1
    )
    track = take(q, rel.argmin(2))
    for j in range(1, 40):
        track[:, j] = 0.8 * track[:, j] + 0.2 * track[:, j - 1]
    return limit(track)


def combine(static, dyn, a, u, s, prior=None, free=None):
    # switches and rotations can change opponents, traps should keep them
    gate = (a[:, :, 1] + a[:, :, 3]).clip(0, 1)
    null = u[:, :, :, 5].max(2)
    crowd = np.maximum(0, u[:, :, :, :5].sum(2).max(2) - 1).clip(0, 1)
    veto = np.maximum(null, crowd)

    def route(g):
        return static + (dyn - static) * g[:, :, None, None]

    fixed = route(gate * (1 - veto))
    p = prior if prior is not None else static
    z = p + (dyn - p) * (gate * (1 - veto))[:, :, None, None]
    if free is None:
        return limit(z)

    def inject(v, relax):
        strength = (0.025 + 0.15 * (a[:, :, 4] + a[:, :, 5]) + 0.10 * relax)[
            :, :, None, None
        ]
        return limit(v + strength * cap(free - v, 9))

    return dict(
        full=inject(z, veto),
        noB=inject(p + (dyn - p) * (0.5 * (1 - veto))[:, :, None, None], veto),
        noC=inject(p, veto),
        noD=inject(p + (dyn - p) * gate[:, :, None, None], 0),
        noE=limit(z),
        noF=inject(fixed, veto),
        BC=limit(route(gate)),
        BCD=limit(fixed),
        D=limit(route(1 - veto)),
        E=inject(static, 0),
        F=p,
    )


def infer(ms, y, s, b, h, stationary, dynamic):
    a, u = signals(ms[0], y, s, stationary)
    ctx = condition(y, s, b, h, stationary, a)
    free = np.mean(draw(ms[1], ctx, 3, 17), axis=(0, 2))
    prior = history(y, s, b, h)
    return combine(stationary, dynamic, a, u, s, prior, free), a, u, ctx
