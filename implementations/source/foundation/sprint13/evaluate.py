from dev import *
import math


def tactical(h, state, threshold):
    on = h >= threshold
    truth = state.bool()

    def edges(a):
        return a[:, 1:] & ~a[:, :-1]

    def rates(a, b):
        return [
            int(a.sum()),
            int(b.sum()),
            int((a & b).sum()),
            float((a == b).float().mean()),
        ]

    out = []
    for k in range(6):
        a, b = on[:, :, k], truth[:, :, k]
        u, v = edges(a), edges(b)
        lag = []
        # nearest unused onset within one second, in truth order
        for n in range(len(a)):
            ts = t.where(u[n])[0].tolist()
            for tick in t.where(v[n])[0].tolist():
                if not ts:
                    break
                m = min(ts, key=lambda z: abs(z - tick))
                if abs(m - tick) <= 5:
                    lag.append(abs(m - tick) / 5)
                    ts.remove(m)
        out.append(
            [
                *rates(a, b),
                int(u.sum()),
                int(v.sum()),
                len(lag),
                float(np.mean(lag)) if lag else None,
            ]
        )
    return out


def route(q, std, y, lock=None):
    risk = std.mean((1, 2)) + (q["temporal"] - q["nearest"]).norm(dim=-1).mean(1)
    if lock is None:
        a = risk[:600].median()
        names = [six, "ABCDE", "temporal"]

        def pick(sel):
            def loss(k):
                d = (q[k][sel] - y[sel]).norm(dim=-1)
                return float(d.square().mean() + 5 * (d.amax(1) > 5).float().mean())

            return min(names, key=loss)

        lock = [
            float(a),
            *[pick((t.arange(len(y)) < 600) & mask) for mask in (risk <= a, risk > a)],
        ]
    a, k, l = lock
    return t.where((risk <= a)[:, None, None], q[k], q[l]), lock


def spread(std, q):
    return (0.65 + std * 0.45 + 0.25 * (q[six] - q["temporal"]).abs()).clamp(0.65, 12)


def calibrate():
    params = {}
    x, j, state = panel(2)
    y = at(x, j)
    for s in seeds:
        q, h = predict(2, s)
        std = load(2)[3]
        _, key = route(q, std, y)
        scale = spread(std, q)
        ratios = ((q[six] - y).abs() / scale).flatten(1).amax(1)[600:]
        th = []
        for k in range(6):
            a = h[:600, :, k]
            b = state[:600, :, k]

            def f(v):
                return float(
                    (2 * (b * (a >= v)).sum() + 0.001)
                    / ((a >= v).sum() + b.sum() + 0.001)
                )

            th.append(max([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], key=f))
        params[str(s)] = [key, float(ratios.sort().values[540]), th]
    dump("lock", params)
    print(params)


def probability(q, y, i, tau):
    std = load(i)[3]
    paths, w = load(i)[6:8]
    point = q[six]
    # Recenter joint branches and smooth with independent Gaussian coordinate noise
    loc = point[:, None] + 0.5 * (paths - q["nearest"][:, None])
    scale = spread(std, q)
    nll = (
        -t.logsumexp(
            w.log()
            - (
                0.5 * ((y[:, None] - loc) / scale[:, None]).square()
                + scale[:, None].log()
                + 0.5 * math.log(2 * math.pi)
            ).sum((2, 3)),
            1,
        )
        / 80
    )

    def draw():
        return loc[t.arange(len(y)), t.multinomial(w, 1)[:, 0]] + scale * t.randn_like(
            y
        )

    def dist(a, b):
        return (a - b).square().sum(2).mean(1).sqrt()

    energy = 0
    for _ in range(20):
        p = draw()
        energy += (dist(p, y) - 0.5 * dist(p, draw())) / 20
    return [
        float(a.float().mean())
        for a in (
            energy,
            nll,
            ((point - y).abs() <= tau * scale).flatten(1).all(1),
            2 * tau * scale,
        )
    ]


def audit(i):
    x, j, state = panel(i)
    y = at(x, j)
    results = {}
    times = []
    audit = []
    probs = []
    locks = json.load(open("evidence/lock.json"))
    for s in seeds:
        t.manual_seed(s)
        key, tau, threshold = locks[str(s)]
        st = time.monotonic()
        q, h = predict(i, s)
        q["route"] = route(q, load(i)[3], None, key)[0]
        q["integrated"], check = bench(x, j, W, s)
        assert t.allclose(check, q["temporal"], atol=0.001)
        q["refit12"], q["refitT"] = bench(x, j, R, s)
        q["center"] = center.expand_as(y)
        times.append(time.monotonic() - st)
        audit.append(tactical(h, state, t.tensor(threshold)))
        probs.append(probability(q, y, i, tau))
        for k, v in q.items():
            assert t.isfinite(v).all()
            results.setdefault(k, []).append(score(v, x, j))
        np.savez_compressed(R / f"pred{i}-{s}", h=h, **q)
        if s == 17:
            a = x[:2].clone()
            a[t.arange(2), :, j[:2]] = t.nan

            def show(k):
                p = a.clone()
                p[t.arange(2), :, j[:2]] = q[k][:2]
                return p

            np.savez(R / f"viz{i}", x=x[:2], obs=a, old=show("temporal"), new=show(six))
    rows = {k: np.stack(v) for k, v in results.items()}
    out = {k: agg(v) for k, v in rows.items()}
    np.savez(R / f"metrics{i}", **rows)
    out["ci"] = {
        k: paired(rows[six].mean(0), rows[k].mean(0))
        for k in ["temporal", "integrated", "refitT", "ABCDE"]
    }
    out.update(
        tactics=audit, prob=probs, seconds=times, each=[agg(v[None]) for v in rows[six]]
    )
    print(i, out[six], out["temporal"], out["route"], flush=True)
    dump(f"panel{i}", out)


if __name__ == "__main__":
    if "--lock" in sys.argv:
        calibrate()
    else:
        for i in (3, 4):
            audit(i)
