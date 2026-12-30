from bench15 import *


def diagnostics():
    t.manual_seed(15)
    x, j, h, d = source("val", "valB")
    a = observed(x, j, 0)[0]
    f = x.clone()
    f[t.arange(len(x)), :, j] = 999
    assert t.equal(a, observed(f, j, 0)[0])
    ds, _ = prepare(a, j)
    info = {}
    for tag in ["base", "B", "AB"]:
        stats0 = []
        for s in seeds:
            net = Net(s)
            net.load_state_dict(t.load(U / f"{tag}{s}.pt"))
            with t.no_grad():
                pred, rep = [
                    t.cat(z)
                    for z in zip(
                        *[net(*[v[b] for v in ds]) for b in t.arange(len(j)).split(128)]
                    )
                ]
                train = t.arange(1000) % 2 == 0
                X = t.cat([rep, t.ones(1000, 1)], 1)
                beta = t.linalg.solve(
                    X[train].T @ X[train] + 0.001 * t.eye(25),
                    X[train].T @ d[train].float(),
                )
                est = X @ beta > 0.5
                acc = t.stack(
                    [(est[(~train) & (d == i)] == i).float().mean() for i in [0, 1]]
                ).mean()
                sv = t.linalg.svdvals(rep - rep.mean(0))
                prob = sv / sv.sum()
                rank = (-(prob * prob.log()).sum()).exp()
                assert rank > 1
                stats0.append(
                    [
                        float(acc),
                        float(rank),
                        float(rep.std(0).mean()),
                        agg(score(pred, x, j)[None])[0],
                    ]
                )
        info[tag] = stats0
    info["support"] = {}
    for s in seeds:
        net = Net(s)
        net.load_state_dict(t.load(U / f"memory{s}.pt"))
        X, J, H = x[-400:], j[-400:], h[-400:]

        # one held-out development batch with unseen identities, previous observations only
        def infer(x, j, h):
            return net(*design(x, j), support(h, j))[0]

        with t.no_grad():
            b = infer(X, J, H)
            perf = lambda p: agg(score(p, X, J)[None])
            perm = t.tensor([2, 4, 1, 0, 3, 7, 8, 9, 5, 6, 10])
            yp = infer(X[:, :, perm], perm.argsort()[J], H[:, :, :, perm])
            diff = float((yp - b).abs().max())
            assert diff < 0.001, diff
            stats1 = dict(
                correct=perf(b),
                shuffled=perf(infer(X, J, H.roll(1, 0))),
                empty=perf(infer(X, J, H * 0)),
                permutationMax=diff,
            )
        # pooled one-step update only on prior B development support
        past = H[:64, -1]
        opt = t.optim.SGD(net.parameters(), lr=0.00005)
        opt.zero_grad()
        (infer(past, J[:64], H[:64, :2]) - at(past, J[:64])).square().mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        with t.no_grad():
            stats1["step"] = perf(infer(X, J, H))
        info["support"][str(s)] = stats1
    save("diagnostics", info)


@t.no_grad()
def smoke():
    x, j, h = read14("valB")
    x, j, h = x[:12], j[:12], h[:12]
    q, X, _ = ingredients(x, j, None)
    y = observed(x, j, 0)[0]
    v = t.load(U / "valBctrl.pt")
    # fresh inference runs on new batch size; stochastic diffusion draws differ
    for k in ["prior", "extended", "adapted", "geo"]:
        assert t.allclose(q[k], v[k][: len(x)], atol=0.01), k
    pol, _ = t.load(U / "policy.pt")
    for arm in arms14:
        z = route15(q, X, arm, pol)
        assert t.isfinite(z).all()
    far = route15(q, X + 1000, groups, pol)
    assert t.isfinite(far).all()
    assert t.equal(batch(y, j, h)["E"], batch(y, j, h)["E"])
    print("fresh inference, all arms, forced fallback, deterministic memory pass")


if __name__ == "__main__":
    diagnostics()
    smoke()
