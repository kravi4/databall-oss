from learn import *


@t.no_grad()
def loadnew(c, s):
    net = Joint(full if c == "future" else c)
    net.load_state_dict(t.load(W / f"{c}{s}.pt")["net"])
    return net.eval()


@t.no_grad()
def check():
    perm = t.tensor([3, 1, 0, 4, 2, 7, 8, 9, 6, 5, 10])
    gen = getnet(17)
    checks = {}
    for mode in ["zero", "forecast", "bridge", "double", "delay"]:
        x, y, m, j = [v[:70] for v in data(mode)]
        d = make(y, m, j, gen)
        dp = make(y[:, :, perm], m[:, :, perm], perm.argsort()[j], gen)
        for s in seeds:
            net = loadnew("future" if mode == "forecast" else full, s)
            p, sd, _, z, alpha, _ = net(d)
            assert (alpha >= 0).all() and t.allclose(
                alpha.sum(2), t.ones_like(alpha[:, :, 0])
            )
            gap = (p - net(dp)[0]).abs().max().item()
            assert gap < 0.001, gap
            checks[mode + str(s)] = gap
            if mode == "forecast":
                assert not m[:, :30].any() and m[:, 30:].all()
                alt = (x + 10000 * m[..., None]).masked_fill(m[..., None], 0)
                assert t.equal(p, net(make(alt, m, j, gen))[0])
            assert t.isfinite(p).all() and sd.min() >= 0.6
    dump("invariants", checks)
    print(max(checks.values()))


if __name__ == "__main__":
    check()
