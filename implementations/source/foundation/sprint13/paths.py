from controls import *
import itertools

center = t.tensor([47.0, 25.0])
home = t.tensor([[57.0, 25], [68, 6], [68, 44], [80, 12], [72, 31]])
perms = t.tensor(list(itertools.permutations(range(5))))


def canonical(y, missing):
    # Both reflections and all within-side assignments, from observations at frame zero.
    n = len(y)
    r = t.arange(n)
    ball = y[:, 0, 10, 0] - 47
    trans = ball.abs() > 15
    sx = ball.sign() * t.where(trans, -1, 1)
    orig = (y[:, 0, 10, 0] - 47) * sx + 47
    prior = home[None].repeat(n, 1, 1)
    prior[:, :, 0] += t.where(trans, orig - 57, 0)[:, None]
    model = t.cat([prior, prior.clone()], 1)
    model[:, 5:, 0] += 4 + 6.4 * trans[:, None]

    def align(sy):
        sg = t.stack([sx, t.full_like(sx, sy)], 1)
        a = (y[:, 0, :10] - center) * sg[:, None] + center
        maps = []
        cost = 0
        for k in [0, 5]:
            d = (model[:, k : k + 5, None] - a[:, None, k : k + 5]).square().sum(3)
            d = d.masked_fill(missing[:, None, k : k + 5], 0)
            mat = sum(d[:, i, perms[:, i]] for i in range(5))
            c, m = mat.min(1)
            cost = cost + c
            maps.append(perms[m] + k)
        return cost, sg, t.cat(maps, 1)

    a, b = align(1), align(-1)
    sg, order = [t.where((a[0] < b[0])[:, None], u, v) for u, v in zip(a[1:], b[1:])]
    order = t.cat([order, t.full((n, 1), 10)], 1)
    z = (y - center) * sg[:, None, None] + center
    return z.gather(2, order[:, None, :, None].expand_as(y)), order, sg


def bank(x):
    return t.cat(
        [canonical(a, t.zeros(len(a), 11, dtype=t.bool))[0] for a in x.split(300)]
    )


def neighbors(z, valid, lib, exclude=None):
    # Exact masked sum of squared distances on subsampled visible players and ball
    a = (z[:, ::4] - center).flatten(1)
    b = (lib[:, ::4] - center).flatten(1)
    m = valid[:, None, :, None].expand(-1, 10, -1, 2).reshape_as(a).float()
    d = m @ b.square().T - 2 * (a * m) @ b.T
    if exclude is not None:
        d[t.arange(len(z)), exclude] = t.inf
    costs, idx = d.topk(12, largest=False)
    return lib[idx], ((costs[:, :1] - costs) / 300).softmax(1)


def joint(x, mask, lib, exclude=None):
    y = x.masked_fill(mask[:, None, :, None], 0)
    z, order, sg = canonical(y, mask)
    valid = ~mask.gather(1, order)
    q, w = neighbors(z, valid, lib, exclude)
    # penalize intersections with visible players and forbidden jumps in candidate branches
    gap = (q[:, :, :, :10, None] - z[:, None, :, None, :10]).square().sum(-1)
    bad = (
        (gap < 2.25)
        & valid[:, None, None, None, :10]
        & (~valid[:, None, None, :10, None])
    ).sum((2, 3, 4))
    w = (w.log() - 0.15 * bad).softmax(1)
    p = q.gather(3, order.argsort()[:, None, None, :, None].expand_as(q))
    p = (p - center) * sg[:, None, None, None] + center
    return t.where(mask[:, None, None, :, None], p, x[:, None]), w, order, sg


def features(x, j, lib, exclude=None):
    r = t.arange(len(x))
    mask = t.arange(11) == j[:, None]
    p, w, order, sg = joint(x, mask, lib, exclude)
    q = p[r, :, :, j]
    avg = (q * w[:, :, None, None]).sum(1)
    spread = ((q - avg[:, None]).square() * w[:, :, None, None]).sum(1).sqrt()
    y = x.masked_fill(mask[:, None, :, None], 0)
    z = (y - center) * sg[:, None, None]
    slots = order.argsort()[r, j]
    opp = z[r, :, order[r, (slots + 5) % 10]]
    ball = z[:, :, 10]
    side = j < 5
    v = opp.diff(dim=1, prepend=opp[:, :1])
    acc = v.diff(dim=1, prepend=v[:, :1])
    prior = (avg - center) * sg[:, None]
    vel = ball.diff(dim=1, prepend=ball[:, :1])
    role = F.one_hot(slots, 10).float()[:, None].expand(-1, 40, -1)
    time = t.linspace(-1, 1, 40)[None, :, None].expand(len(x), -1, -1)
    # context of every visible player in geometric role order
    ctx = z.gather(2, order[:, None, :, None].expand_as(z)).masked_fill(
        (order == j[:, None])[:, None, :, None], 0
    )
    desc = t.cat(
        [
            opp / 35,
            v / 3,
            acc / 2,
            ball / 35,
            vel / 7,
            prior / 35,
            spread / 5,
            (opp - prior) / 15,
            role,
            time,
            ctx.flatten(2) / 35,
        ],
        2,
    )
    return (desc, opp, prior, spread, sg, slots, q, w)


def cache(i):
    x, j, state = panel(i)
    lib = bank(panel(0)[0])
    if i == 1:
        lib = t.cat([lib, bank(x)])
    parts = []
    for h in t.arange(len(x)).split(125):
        parts.append(
            features(x[h], j[h], lib, h + (7200 if i == 1 else 0) if i < 2 else None)
        )
    d = list(map(t.cat, zip(*parts)))
    for seed in seeds:
        with t.no_grad():
            net = temporal(seed)
            base = t.cat(
                [net(*design(x[h], j[h])) for h in t.arange(len(x)).split(200)]
            )
        t.save(base, R / f"base{i}-{seed}.pt")
    t.save(d, R / f"data{i}.pt")
    print(i, "cache", d[0].shape, flush=True)


if __name__ == "__main__":
    for i in range(5):
        cache(i)
