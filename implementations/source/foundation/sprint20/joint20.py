from route20 import *


def joint20(x, ids, router):
    out = {}
    x = x[:120]
    ids = ids[:120]
    n = len(x)
    r = t.arange(n)
    for k in range(1, 6):
        slots = ids[:, :k]
        target = gathertracks(x, slots)
        missing = t.zeros(n, 11, dtype=t.bool).scatter_(1, slots, True)
        y = x.masked_fill(missing[:, None, :, None], 0)
        left = slots[:, 0] < 5
        other = t.where(left[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
        own = t.where(left[:, None, None, None], y[:, :, :5], y[:, :, 5:10])
        rim = t.stack(
            [t.where(other[..., 0].mean(2) > 47, 88.75, 5.25), t.full((n, 40), 25.0)], 2
        )
        d = rim[:, :, None] - other
        cand = (
            other
            + d
            / dist(d).clamp_min(1)[..., None]
            * t.where(left, -3.0, 3.0)[:, None, None, None]
        )
        cost = dist(cand[:, :, :, None] - own[:, :, None])
        valid = ~missing[:, :5] & ~missing[:, 5:10]
        perms = tinyperms(5)
        for gap in [False, True]:
            costs = cost.mean(1) * valid[:, None]
            if gap:
                for tick in [7, 32]:
                    delta = dist(cand[:, tick, :, None] - target[:, tick, None])
                    costs.scatter_add_(
                        2, (slots % 5)[:, None].expand(-1, 5, -1), delta * 1.4
                    )
            energy = sum(costs[:, perms[:, i], i] for i in range(5))
            weights = (-energy / 2).softmax(1)
            paths = []
            indices = []
            # diversify over coherent assignments and anticipatory movements
            order = weights.argsort(1, descending=True)
            for b in range(8):
                assignment = perms[order[:, b]].gather(1, slots % 5)
                indices.append(assignment)
                p = gathertracks(cand, assignment)
                if b % 3:
                    p = p + (1 if b % 3 == 1 else -1) * 0.55 * p.diff(
                        dim=1, prepend=p[:, :1]
                    )
                if gap:
                    u = t.linspace(0, 1, 26)[None, :, None, None]
                    p[:, 7:33] += (1 - u) * (target[:, 7:8] - p[:, 7:8]) + u * (
                        target[:, 32:33] - p[:, 32:33]
                    )
                paths.append(separate(p, y, missing))
            sl = slice(8, 32) if gap else slice(None)
            a = target[:, sl]
            paths = t.stack(paths, 1)[:, :, sl]
            pred = paths[:, 0]
            if k == 1 and not gap:
                pred = router[:n, :, None]
                paths = t.cat([pred[:, None], paths], 1)
            err = dist(paths - a[:, None]).square().mean((2, 3))
            cross = a[:, :, 0, 0] - a[:, :, k - 1, 0]
            sel = (cross[:, 1:] * cross[:, :-1] < 0).any(1)
            key = f"{k}-{int(gap)}"
            out[key] = dict(
                rmse=err[:, 0].mean().sqrt(),
                identity=metrics_id(pred, a),
                oracle=err.amin(1).mean().sqrt(),
                spread=paths.std(1).mean(),
                entropy=-(weights * weights.clamp_min(1e-12).log()).sum(1).mean(),
                cross=sel.sum(),
                crossID=metrics_id(pred[sel], a[sel]) if sel.any() else None,
                revision=(indices[0] != early).float().mean() if gap else 0.0,
            )
            if not gap:
                early = indices[0]
            np.savez_compressed(
                M / f"joint{key}.npz",
                paths=paths,
                weights=weights,
                order=order,
                indices=t.stack(indices, 1),
            )
    return out
