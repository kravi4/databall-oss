from transport17 import *


@lru_cache(None)
def trained(s, cf):
    net = World()
    net.load_state_dict(t.load(J / f"net{s}-{cf}.pt"))
    return net.eval()


def project(q, y, j):
    return separate(q[:, :, None], y, t.arange(11)[None] == j[:, None])[:, :, 0]


def assign(y, j, p):
    yy = y.clone()
    yy[t.arange(len(j)), :, j] = p
    left = t.where((j < 5)[:, None, None, None], yy[:, :, :5], yy[:, :, 5:10])
    right = t.where((j < 5)[:, None, None, None], yy[:, :, 5:10], yy[:, :, :5])
    cost = t.cdist(left, right)
    # temporal soft assignments regularized by global cost
    w = sink(0.55 * cost + 0.45 * cost.mean(1, True))[t.arange(len(j)), :, j % 5]
    delta = right - p[:, :, None]
    return p + 0.23 * (w[..., None] * delta.clamp(-4, 4)).sum(2)


def draw(net, h, s):
    n = len(h)
    r = t.arange(n)
    gen = t.Generator().manual_seed(178 + s)

    def noise(k):
        return t.randn(1, k, generator=gen).expand(n, -1)

    mu, lp, sd = net.branches(h)
    paths = []
    for _ in range(4):
        k = (lp.exp().cumsum(1) < t.rand(1, generator=gen)).sum(1).clamp_max(3)
        md = mu[r, k] + sd[r, k, None] * noise(10)
        va = net.gen(t.cat([h, noise(4)], 1))
        v = noise(10)
        for a, b in zip(
            [0.02, 0.12, 0.32, 0.55, 0.78, 0.92], [0.12, 0.32, 0.55, 0.78, 0.92, 1.0]
        ):
            eps = net.noise(t.cat([h, t.full((n, 1), a), v], 1))
            clean = ((v - (1 - a) ** 0.5 * eps) / a**0.5).clip(-2, 2)
            v = b**0.5 * clean + (1 - b) ** 0.5 * eps
        paths.append(t.stack([md, va, v]))
    return t.stack(paths, 1)


@t.no_grad()
def infer(y, j):
    f, p, g = encode(y, j)

    def lift(z):
        return p + 6 * decode(z) * g[:, None]

    def mean(z):
        return t.stack(z).mean(0)

    rows = []
    dist = []
    for s in seeds:
        plain = trained(s, False)(f)
        net = trained(s, True)
        h, game, a, b, clock, direct, path = net(f)
        # marginalize strategy to a uniform embedding for the tactical branch
        u = t.cat([h[:, :48], t.ones(len(j), 3) / 3], 1)
        l, r, _ = net.act(u).split([5, 3, 4], 1)
        w = t.cat([u, l.softmax(1), r.softmax(1)], 1)
        tactic = net.path(t.cat([w, net.goal(w)], 1))
        rows.append((plain[5], tactic, plain[6], path, game, a, b, clock))
        dist.append(draw(net, h, s))
    direct, tactic, hierarchy, cf, game, a, b, clock = map(mean, zip(*rows))
    knots = t.cat(dist, 1)
    paths = t.stack([t.stack([project(lift(v), y, j) for v in q]) for q in knots])
    branch = paths.mean((0, 1))
    q = dict(
        base=lift(direct),
        B=lift(tactic),
        C=lift(hierarchy),
        D=branch,
        E=assign(y, j, p),
        F=lift(cf),
    )
    preds = {}
    for arm in arms:
        mixed = q["base"] if arm == "base" else t.stack([q[k] for k in arm]).mean(0)
        preds[arm] = project(0.55 * p + 0.45 * mixed, y, j)
    for name, est in zip(["mdn", "latent", "diffusion"], paths):
        preds[name] = est.mean(0)
    return preds, paths, (game, a, b, clock), p


def tactical(out, a, b, c):
    game, l, r, clock = out
    pred = t.stack([l.argmax(1), 5 + r.argmax(1)], 1)
    cm = t.bincount((8 * a + pred).flatten(), minlength=64).reshape(8, 8)
    rec = cm.diag() / cm.sum(1).clamp_min(1)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    left, right = clock.chunk(2, 1)
    iou = (t.minimum(right, c) - t.maximum(left, b)).relu() / (
        t.maximum(right, c) - t.minimum(left, b)
    ).clamp_min(1)
    return dict(
        acc=(a == pred).float().mean(0),
        majority=t.stack([cm[:5].sum(1).max(), cm[5:].sum(1).max()]) / len(a),
        confusion=cm,
        recall=rec,
        macro=f1.mean(),
        classes=int((cm.sum(0) > 0).sum()),
        iou=iou.mean(),
        onset=(left - b).abs().mean() / 5,
        offset=(right - c).abs().mean() / 5,
    )


def uncertainty(paths, truth):
    out = {}
    for n, z in zip(["mdn", "latent", "diffusion"], paths):
        e = (z - truth).square().sum(-1).mean(2).sqrt()
        pair = (
            t.cdist(z.transpose(0, 1).flatten(2), z.transpose(0, 1).flatten(2))
            / 40**0.5
        )
        # fixed 1 ft isotropic kernel per coordinate
        logp = (
            t.logsumexp(-20 * e.square(), 0) - np.log(len(e)) - 40 * np.log(2 * np.pi)
        )
        out[n] = dict(
            energy=e.mean() - 0.5 * pair.mean(),
            diversity=pair.mean(),
            oracle=e.amin(0).mean(),
            nll=-logp.mean() / 40,
            collapse=(pair.mean((1, 2)) < 0.5).float().mean(),
            coverage=((truth >= z.amin(0)) & (truth <= z.amax(0))).float().mean(),
        )
    return out
