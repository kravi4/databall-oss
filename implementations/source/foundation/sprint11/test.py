from eval11 import *
import pilot


def checks():
    t.manual_seed(9)
    x, j = read(1)
    x = x[:100]
    j = j[:100]
    for f in ("0", "2", "5", "10", "20", "train", "mixed", "future"):
        y, m = view(x, j, f)
        b = anchor(y, m)
        yy, mm = view(x + 1000 * m[..., None], j, f)
        assert t.equal(yy, y) and t.equal(mm, m)
        if f.isdigit():
            assert at(m, j).sum() == (40 - int(f)) * len(x)
        a, q, w = features(y, m, b, j)
        perm = t.randperm(11)
        aa, qq, ww = features(
            y[:, :, perm], m[:, :, perm], b[:, :, perm], perm.argsort()[j], perm
        )
        assert t.allclose(a, aa, atol=1e-5)
        for seed in seeds:
            net = load("ABCDEF", seed)
            assert t.allclose(net(a, q)[0], net(aa, qq)[0], atol=0.0001)
    print("Pass: all masks, perturbations and within-entity metadata permutations")
    y, m = view(x, j, "0")
    b = anchor(y, m)
    a, q, w = features(y, m, b, j)
    for s in seeds:
        net = load("ABCDEF", s)
        out = net(a, q)
        mu, sigma, u, logits, z = out
        ll, _ = logdensity(mu, sigma, u, logits, at(x, j), w)
        cov = t.diag(sigma[0, :, 0].flatten().square()) + t.outer(
            u[0, :, 0].flatten(), u[0, :, 0].flatten()
        )
        dist = t.distributions.MultivariateNormal(mu[0, :, 0].flatten(), cov)
        assert t.allclose(ll[0, 0], dist.log_prob(at(x, j)[0].flatten()), atol=0.001)
        print(
            "Pass: dense likelihood. Validation subset effective rank",
            s,
            diagnostics(z.flatten(0, 1)),
        )
    for mode in ("mixed", "future"):
        y, m = view(x, j, mode)
        values = classical(y, m, anchor(y, m))
        for i in range(3):
            r = pilot.controls(
                y[i].masked_fill(m[i, ..., None], t.nan).numpy(), mode == "future"
            )
            for k, v in r.items():
                assert np.allclose(
                    values["CV" if k == "velocity" else k][i].numpy()[m[i]],
                    v[m[i]],
                    atol=0.001,
                ), k
    print("Pass: batched classical controls")


if __name__ == "__main__":
    checks()
