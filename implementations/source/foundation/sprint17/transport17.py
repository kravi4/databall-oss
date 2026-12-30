from fit17 import *


def sink(cost):
    v = -cost / 1.4
    for _ in range(50):
        v = v - v.logsumexp(-1, True)
        v = v - v.logsumexp(-2, True)
    return v.exp()


from identity import tinyperms


def separate(p, y, missing):
    # alternating separation and reachable projection
    n, h, k, _ = p.shape
    for _ in range(3):
        other = t.cat([p, y[:, :, :10]], 2)
        d = p[:, :, :, None] - other[:, :, None]
        r = d.norm(dim=-1, keepdim=True)
        good = t.cat([t.ones(n, k, dtype=t.bool), ~missing[:, :10]], 1)
        push = (
            d / r.clamp_min(0.05) * (2.2 - r).relu() * good[:, None, None, :, None]
        ).sum(3)
        p = (
            clip((p + 0.48 * push).transpose(1, 2).reshape(-1, h, 2))
            .reshape(n, k, h, 2)
            .transpose(1, 2)
        )
    return p


def joint(y, ids, h, gap):
    n = len(y)
    k = ids.shape[1]
    r = t.arange(n)
    miss = t.zeros(n, 11, dtype=t.bool).scatter_(1, ids, True)
    off = ids[:, 0] < 5
    opp = t.where(off[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
    own = t.where(off[:, None, None, None], y[:, :, :5], y[:, :, 5:10])
    costs = t.cdist(opp, own).masked_fill(
        (t.arange(5) == (ids % 5)[:, :, None]).any(1)[:, None, None, :], 50
    )
    order = costs.amin(-1).mean(1).topk(k).indices
    cand = opp.gather(2, order[:, None, :, None].expand(-1, 40, -1, 2)).clone()
    direction = t.where(opp[..., 0].mean((1, 2)) > 47, 1, -1)
    cand[..., 0] += ((1 - 2 * off.long()) * direction * 3)[:, None, None]
    per = tinyperms(k)
    cost = t.zeros(n, k, k)
    if h is not None:
        for i in range(k):
            cost[:, i] += memory16(h, ids[:, i])[:, :, 6].gather(1, order) * 3
    if gap:
        a = gathertracks(y, ids)
        for tick, dt in [(7, -1), (32, 1)]:
            cost += t.cdist(a[:, tick], cand[:, tick]) / 4
            cost += (
                t.cdist(
                    a[:, tick] - a[:, tick + dt], cand[:, tick] - cand[:, tick + dt]
                )
                * 0.5
            )
    soft = sink(cost)
    prob = sum(soft[:, i, per[:, i]].clamp_min(1e-9).log() for i in range(k)).softmax(1)
    sel = per[prob.argmax(1)]
    p = cand.gather(2, sel[:, None, :, None].expand(-1, 40, -1, 2))
    if gap:
        alpha = t.linspace(0, 1, 26)[None, :, None, None]
        p[:, 7:33] += (1 - alpha) * (a[:, 7:8] - p[:, 7:8]) + alpha * (
            a[:, 32:33] - p[:, 32:33]
        )
        p[:, :8] = a[:, :8]
        p[:, 32:] = a[:, 32:]
    p = separate(p, y, miss)
    return p, prob, sel, per


def multi(x, j, h):
    out = {}
    x = x[:120]
    j = j[:120]
    h = h[:120] if h is not None else None
    for k in range(1, 6):
        ids = (j // 5)[:, None] * 5 + (j[:, None] + t.arange(k)) % 5
        truth = gathertracks(x, ids)
        for gap in [False, True]:
            m = (
                t.zeros(len(x), 11, dtype=t.bool)
                .scatter_(1, ids, True)[:, None]
                .expand(-1, 40, -1)
                .clone()
            )
            if gap:
                m[:, :8] = False
                m[:, 32:] = False
            y = x.masked_fill(m[..., None], 0)
            for mode in (["cold", "history"] if h is not None else ["cold"]):
                pred, prob, sel, per = joint(
                    y, ids, h if mode == "history" else None, gap
                )
                sl = slice(8, 32) if gap else slice(None)
                z = y.clone()
                z.scatter_(2, ids[:, None, :, None].expand_as(pred), pred)
                z = t.where(m[..., None], z, x)
                p = pred[:, sl]
                a = truth[:, sl]
                # mixture over coherent permutations, score the least-error identity assignment
                c = (p[:, :, :, None] - a[:, :, None]).square().sum(-1).mean(1)
                inv = sel.argsort(1)
                distance = sum(
                    c[t.arange(len(j))[:, None], inv[:, per[:, i]], i] for i in range(k)
                )
                ix = distance.argmin(1)
                cross = (t.cdist(a, a) + 100 * t.eye(k)).amin((1, 2, 3)) < 5
                out[f"{k}-{int(gap)}-{mode}"] = dict(
                    metrics=agg(stats(z, x, m)[None]),
                    id=metrics_id(p, a),
                    entropy=-(prob * prob.clamp_min(1e-10).log()).sum(1).mean(),
                    nll=-prob[t.arange(len(j)), ix].clamp_min(1e-10).log().mean(),
                    close=cross.sum(),
                    closeID=metrics_id(p[cross], a[cross]) if cross.any() else None,
                    returnError=(
                        (p[:, -1] - truth[:, 32]).norm(dim=-1).mean() if gap else None
                    ),
                )
    return out
