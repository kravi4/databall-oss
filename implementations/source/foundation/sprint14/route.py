from expert import *
from cache import tests

groups = "ABCDEF"
arms14 = list(
    dict.fromkeys(
        [
            "base",
            *groups,
            *[groups[:k] for k in range(2, 7)],
            *[groups.replace(k, "") for k in groups],
        ]
    )
)


def prepare_case(n, l):
    x, j, h = read14(n)
    y, m = observed(x, j, l)
    vals = t.load(T / f"case{n}{l}.pt")
    raw = anchor14(y, m).masked_fill(m.all(1)[:, None, :, None], 0) if l else y
    z = clean(y, m) if l else y
    vals["role"] = expert(z, j)
    vals["unfiltered"] = expert(raw, j) if l else vals["role"]
    # Clean and noisy strata inferred using acceleration of observed players
    jerk = (
        shift(raw[:, :, 0:10], -1) + shift(raw[:, :, 0:10], 1) - 2 * raw[:, :, 0:10]
    ).norm(dim=-1)
    stratum = (jerk[:, 1:-1].flatten(1).median(1).values > 0.45).long() * 2 + (
        j >= 5
    ).long()
    vals["fusion"] = clip(0.5 * vals["role"] + 0.5 * vals["local"])
    vals["anonymous"] = 0.5 * vals["unfiltered"] + 0.5 * vals["rawlocal"]
    vals["carrier"] = clip(snap(vals["fusion"], z, j))
    return vals, stratum, x, j


def menu(arm, history):
    keys = ["final", "smooth", "refit", "motion"]
    if "C" in arm:
        keys.append("clean")
    if "A" in arm:
        keys += (
            ["role", "fusion", "local", "carrier"]
            if "C" in arm
            else ["unfiltered", "anonymous", "rawlocal"]
        )
    if "D" in arm:
        keys.append("orig")
    if "B" in arm:
        keys.append("adapted")
        if "D" in arm:
            keys.append("mixed")
    if history and "E" in arm:
        keys += ["h1", "h3"]
    return keys


def stack(q, keys):
    return t.stack([q[k] for k in keys], 2)


def loss(z, y):
    d = (z - y).norm(dim=-1)
    return d.square().mean(1) + 9 * (d.amax(1) > 5).float()


def optimize(z, y, keys):
    # Sparse greedy addition, cost in relative inference units
    cost = t.tensor(
        [
            {
                "motion": 0.0,
                "orig": 6.0,
                "mixed": 6.0,
                "h3": 0.1,
                "h1": 0.1,
                "fusion": 3.0,
                "carrier": 3.0,
            }.get(k, 1.0)
            for k in keys
        ]
    )
    best = t.inf
    weights = t.zeros(len(keys))
    for k in range(6):
        curves = []
        for alpha in ([1.0] if k == 0 else [0.15, 0.33, 0.5]):
            w = (1 - alpha) * weights + alpha * t.eye(len(keys))
            pred = t.einsum("ntkc,sk->nstc", z, w)
            d = (pred - y[:, None]).norm(dim=-1)
            risks = (d.square().mean(2) + 9 * (d.amax(2) > 5).float()).mean(
                0
            ) + 0.018 * ((w > 0).float() @ cost)
            v, idx = risks.min(0)
            curves.append((float(v), w[idx]))
        risk, candidate = min(curves, key=lambda a: a[0])
        if risk >= best:
            break
        best = risk
        weights = candidate
    return weights


def getroute(arm, history, cache):
    keys = menu(arm, history)
    z = []
    u = []
    g = []
    for q, group, x, j in cache:
        n = 3 * len(j) // 4
        z.append(stack(q, keys)[:n])
        u.append(at(x, j)[:n])
        g.append(group[:n])
    pred = t.cat(z)
    target = t.cat(u)
    group = t.cat(g)
    rows = []
    for i in range(4):
        sel = group == i
        if sel.sum() < 20:
            sel = group % 2 == i % 2
        rows.append(optimize(pred[sel], target[sel], keys))
    return keys, t.stack(rows)


def apply(q, group, arm, policy):
    keys, w = policy
    if "F" in arm:
        z = (stack(q, keys) * w[group, None, :, None]).sum(2)
    else:
        # Fixed reference mixture for feature screens without validation routing
        keep = [
            k
            for k in keys
            if k
            not in [
                "motion",
                "smooth",
                "h1",
                "role",
                "carrier",
                "rawlocal",
                "local",
                "unfiltered",
            ]
        ]
        z = t.stack([q[k] * (0.1 if k in ["mixed", "orig"] else 1) for k in keep]).sum(
            0
        ) / sum(0.1 if k in ["mixed", "orig"] else 1 for k in keep)
    return t.where(t.isfinite(z).all((1, 2))[:, None, None], z, q["smooth"])


def trainroute():
    routes = {}
    record = {}
    for history, n in [(False, "val"), (True, "valB")]:
        cache = [prepare_case(n, l) for l in (0, 1)]
        policies = {}
        for arm in arms14:
            if "F" in arm:
                policies[arm] = getroute(arm, history, cache)
            else:
                policies[arm] = (menu(arm, history), None)
        quant = []
        for q, group, x, j in cache:
            pred = apply(q, group, groups, policies[groups])
            scale = unc(q, history)
            ratios = (
                ((pred - at(x, j)).abs() / scale).flatten(1).amax(1)[3 * len(x) // 4 :]
            )
            quant.append(float(t.quantile(ratios, 0.91, interpolation="higher")))
        routes[history] = policies, quant
        record[n] = dict(
            coverage_scale=quant,
            weights={
                k: [keys, w.tolist()]
                for k, (keys, w) in policies.items()
                if w is not None
            },
        )
        print(n, record[n]["weights"][groups], flush=True)
    t.save(routes, T / "route.pt")
    dump("route", record)


def unc(q, history):
    return (
        0.6
        + 0.18 * q["mixedSpread" if history else "origSpread"]
        + 0.13 * (q["refit"] - q["smooth"]).abs()
    )


if __name__ == "__main__":
    trainroute()
