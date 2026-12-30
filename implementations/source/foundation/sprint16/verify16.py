from predict16 import *


@t.no_grad()
def verify():
    x, j, h, g = source("val", "valB")
    y = observed(x, j, 0)[0]
    info = {}
    for inv in [False, True]:
        p, z, a, d = predict(y, j, None, inv)
        f = t.arange(len(j)) % 2 == 0
        X = t.cat([z, t.ones(len(j), 1)], 1)
        beta = t.linalg.solve(
            X[f].T @ X[f] + 0.001 * t.eye(X.shape[1]), X[f].T @ g[f].float()
        )
        est = X @ beta > 0.5
        acc = t.stack(
            [(est[(~f) & (g == i)] == i).float().mean() for i in [0, 1]]
        ).mean()
        w = t.linalg.svdvals(z - z.mean(0))
        w = w / w.sum()
        q = predict(
            y + 0.3 * t.randn(y.shape, generator=t.Generator().manual_seed(31)),
            j,
            None,
            inv,
        )[0]
        info[str(inv)] = dict(
            rank=(-(w * w.log()).sum()).exp(),
            domain=acc,
            metrics=agg(score(p, x, j)[None]),
            noise=(q - p).norm(dim=-1).mean(),
            mirror=(flip(predict(flip(y), j, None, inv)[0]) - p).norm(dim=-1).mean(),
        )
    x, j, h, y = [a[-60:] for a in [x, j, h, y]]
    xx = x.clone()
    xx[t.arange(len(x)), :, j] = 999
    assert t.equal(observed(xx, j, 0)[0], y)
    perm = t.tensor([3, 4, 1, 2, 0, 7, 6, 8, 9, 5, 10])
    p = predict(y, j, h)[0]
    diff = (
        (p - predict(y[:, :, perm], perm.argsort()[j], h[:, :, :, perm])[0]).abs().max()
    )
    assert diff < 0.001
    info["permutation"] = diff
    info["shuffled"] = agg(score(predict(y, j, h.roll(1, 0))[0], x, j)[None])
    info["true"] = agg(score(p, x, j)[None])
    out = multi(x, j, h)
    assert len(out) == 20
    rows = np.load(U / "Crows.npz")
    for name, r, c in [
        ("ABCDEF", 3.150, 46.92),
        ("A", 2.997, 52.67),
        ("physical", 2.999, 51.75),
        ("signature", 2.916, 57.33),
    ]:
        m = agg(rows[name][None])
        assert abs(m[0] - r) < 0.0006 and abs(100 * m[4] - c) < 0.006
        info[name] = m
    save("verify", info)
    print("probe, masking, permutation, history, joint smoke and 044 replay OK")


if __name__ == "__main__":
    verify()
