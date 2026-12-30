from route import *


def test(n, l):
    st = time.monotonic()
    q, g, x, j = prepare_case(n, l)
    linked = "h1" in q
    routes = t.load(T / "route.pt")
    policies, tau = routes[linked]
    z = {k: apply(q, g, k, policies[k]) for k in arms14}
    z["zeroShot"] = apply(q, g, "ACDEF", routes[False][0]["ACDEF"])
    for k, v in q.items():
        if not k.endswith("Spread"):
            z[k] = v
    target = at(x, j)
    a = z[groups]
    scale = unc(q, linked) * tau[min(1, l)]
    draws = t.load(T / ("draws" + n + str(l) + ("mixed" if linked else "orig") + ".pt"))

    def gap14(d):
        return d.square().sum(-1).mean(-1).sqrt()

    energy = (
        gap14(draws - target).mean()
        - 0.5 * gap14(draws[:, None] - draws[None, :]).mean()
    )
    diversity = gap14(draws[:, None] - draws[None, :]).sum() / 30 / len(x)
    rows = {k: score(v, x, j) for k, v in z.items()}
    assert all(np.isfinite(v).all() for v in rows.values())
    out = {k: agg(v[None]) for k, v in rows.items()}
    out["diag"] = dict(
        count=len(x),
        energy=float(energy),
        diversity=float(diversity),
        coverage=float(((a - target).abs() <= scale).flatten(1).all(1).float().mean()),
        width=float(2 * scale.mean()),
        success=int(rows[groups][:, 4].sum()),
        ci={
            k: paired(rows[groups], rows[k])
            for k in ["integrated", "final", "refit", "zeroShot"]
        },
        seconds=time.monotonic() - st,
    )
    np.savez_compressed(T / f"pred{n}{l}", **z, g=g, j=j)
    np.savez_compressed(T / f"stats{n}{l}", **rows)
    dump(n + str(l), out)
    if (n, l) in [
        ("original", 0),
        ("original", 1),
        ("transfer", 0),
        ("zone", 0),
        ("hard", 0),
    ]:
        b = observed(x, j, l)[0][:2].clone()
        b[t.arange(2), :, j[:2]] = t.nan

        def display(k):
            p = b.clone()
            p[t.arange(2), :, j[:2]] = z[k][:2]
            return p

        np.savez(
            T / f"vis{n}{l}", x=x[:2], obs=b, old=display("final"), new=display(groups)
        )
    print(
        n,
        l,
        *[
            (k, round(out[k][0], 3), round(out[k][4], 4))
            for k in ["final", "refit", "zeroShot", groups]
        ],
        flush=True,
    )


if __name__ == "__main__":
    for name, l in tests:
        if (T / f"case{name}{l}.pt").is_file():
            test(name, l)
