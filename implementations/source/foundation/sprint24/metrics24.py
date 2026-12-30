import numpy as np

ticks = np.arange(1, 81)


def uniform(n, m):
    return np.tile(np.rint(np.arange(1, m + 1) * 16 / m).astype(int) * 5, (n, 1))


def rows(p, a, hidden):
    d = ((p[:, :, :, None] - a[:, :, None]) ** 2).sum(-1)
    straight = np.diagonal(d, axis1=2, axis2=3)
    flip = np.diagonal(d[..., ::-1], axis1=2, axis2=3)
    cost = lambda x: ((x > 25) * 1000 + x.clip(max=26)).sum(2)
    rev = cost(flip) < cost(straight)
    hits = (straight <= 25).sum(2)
    glob = np.maximum(
        (hits * hidden * ~rev).sum(1), ((flip <= 25).sum(2) * hidden * rev).sum(1)
    )
    return np.stack(
        [
            hidden.sum(1) * 2,
            (hits * hidden).sum(1),
            ((hits == 2) | ~hidden).all(1),
            (straight.sum(2) * hidden).sum(1),
            glob,
        ],
        1,
    ).astype(float)


def stats(r, rot):
    den, h, w, e, i = r.sum(0)
    return np.array([w / len(r), h / den, np.sqrt(e / den), r[rot, 2].mean(), i / den])
