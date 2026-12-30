from assoc import *


def gathertracks(x, j):
    return x.gather(2, j[:, None, :, None].expand(-1, x.shape[1], -1, 2))


def tinyperms(k):
    return t.tensor(list(itertools.permutations(range(k))))


def matching(cost, per):
    # cost[n,i,j] assigning row i to col j
    return sum(cost[:, i, per[:, i]] for i in range(len(per[0])))


def metrics_id(est, true):
    n, h, k, _ = est.shape
    per = tinyperms(k)
    costs = (est[:, :, :, None] - true[:, :, None]).square().sum(-1)
    pi = (matching(costs.mean(1), per).min(1).values.mean() / k).sqrt()
    # maximize valid five-foot matches before minimizing distance
    c = costs.reshape(-1, k, k)
    best = per[matching((c > 25).float() * 1000 + c.clamp_max(26), per).argmin(1)]
    hit = c.gather(2, best[:, :, None])[:, :, 0] <= 25
    ix = best.reshape(n, h, k)
    ok = hit.reshape(n, h, k)
    switches = ((ix[:, 1:] != ix[:, :-1]) & ok[:, 1:] & ok[:, :-1]).sum()
    counts = (F.one_hot(ix, k) * ok[:, :, :, None]).float().sum(1)
    correct = matching(counts, per).amax(1).sum()
    return [float(pi), float(correct / (n * h * k)), int(switches)]


def gaps(q):
    # permuted tracklets after return, observations at tick 39 restore known identity
    n, h, k, _ = q.shape
    r = t.arange(n)
    per = tinyperms(k)
    idx = per[t.randint(len(per), (n,), generator=t.Generator().manual_seed(230))]
    track = gathertracks(q[:, 32:39], idx)
    v = (q[:, 7] - q[:, 5]) * 0.5
    pred = q[:, 7] + v * 3
    match = (pred[:, :, None] - track[:, None, 0]).square().sum(-1) / 120
    post = -matching(match, per)
    end = (q[:, 39, :, None] - track[:, None, -1]).square().sum(-1) / 5
    revised = post - matching(end, per)

    def solve(a):
        p = per[a.argmax(1)]
        goals = gathertracks(track, p)[:, 0]
        u = t.arange(1, 25)[None, :, None, None] / 25
        return q[:, 7:8] * (1 - u) + goals[:, None] * u

    return solve(post), solve(revised), revised.softmax(1), idx, track


def jointtest(name):
    x, j, h = read14(name)
    x = x[:120]
    j = j[:120]
    r = t.arange(len(x))
    out = {}
    store = {}
    for k in range(1, 6):
        ids = j[:, None] // 5 * 5 + (j[:, None] + t.arange(k)) % 5
        q = gathertracks(x, ids)
        m = t.zeros(len(x), 11, dtype=t.bool)
        m.scatter_(1, ids, True)
        erased = m[:, None].expand(-1, 40, -1)
        y = x.masked_fill(erased[..., None], 0)
        # same-team hidden rows have identical information except prior history
        if h is not None:
            a = memory(h[:120], j, 3)
            a = t.where(erased[..., None], a, y)
        else:
            a = anchor14(y, erased)
        guess = a.clone()
        for slot in ids.T:
            guess[r, :, slot] = refpred(a, slot, "refit" if h is None else "adapted")
        samples = sample14(y, erased, guess, 17, "orig" if h is None else "mixed", 3)
        pooled = 0.92 * guess + 0.08 * samples.mean(0)
        # uniform identity marginal when there are no anchors
        if h is None:
            hidden = gathertracks(pooled, ids).mean(2)
            for slot in ids.T:
                pooled[r, :, slot] = hidden
        early, late, post, idx, track = gaps(q)
        mask = erased.clone()
        mask[:, :8] = False
        mask[:, 32:] = False
        causal = x.clone()
        causal[:, 8:32] = x[:, 7:8]
        causal = t.where(mask[..., None], causal, x)

        def evaluate(tag, p, gap=False):
            rows = stats(p, x, mask if gap else erased)
            if gap:
                rows[:, 6] -= 8
            pred = gathertracks(p, ids)
            key = tag + str(k)
            store[key] = pred.numpy()
            out[key] = [
                agg(rows[None]),
                metrics_id(pred[:, 8:32], q[:, 8:32]) if gap else metrics_id(pred, q),
            ]

        evaluate("full", pooled)
        evaluate("causal", causal, True)
        for key, u in [("return", early), ("revised", late)]:
            p = x.clone()
            for a1, slot in enumerate(ids.T):
                p[r, 8:32, slot] = u[:, :, a1]
            evaluate(key, p, True)
        out[f"prob{k}"] = [
            float(post.max(1).values.mean()),
            float(
                (tinyperms(k)[post.argmax(1)] == idx.argsort(1)).all(1).float().mean()
            ),
            1 / math.factorial(k),
        ]
        if k == 3:
            np.savez(
                T / f"vis{name}",
                x=x[:2],
                obs=x.masked_fill(mask[..., None], t.nan)[:2],
                old=causal[:2],
                new=p[:2],
            )
    np.savez_compressed(T / f"joint{name}", **store)
    dump("joint" + name, out)


if __name__ == "__main__":
    import math

    for name in ("original", "transfer"):
        jointtest(name)
