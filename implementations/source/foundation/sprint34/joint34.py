"""Joint revision and boundary-conditioned prediction intervals."""

from visual34 import *


def exchange(path, z):
    # Search short internal same-team swaps bounded by two independent
    # observations. Require a unique mutual pairing and a jump at entry.
    a = path.copy()
    valid = z["near"] <= 3
    pairs = (slots[:, None] // 5 == slots[None, :] // 5) & (slots[:, None] != slots)
    changed = np.zeros(a.shape[:-1], bool)
    for width in (4, 3, 2, 1):
        l = a[:, : -width - 1]
        r = a[:, width + 1 :]
        x = a[:, 1:-width]
        y = a[:, width:-1]
        base = norm(l - x) + norm(r - y)
        cost = norm(l[..., None, :] - x[:, :, None]) + norm(
            r[..., None, :] - y[:, :, None]
        )
        delta = base[..., None] - cost
        both = delta + delta.swapaxes(-1, -2)
        anchored = valid[:, : -width - 1] & valid[:, width + 1 :]
        use = (
            pairs
            & anchored[..., None]
            & anchored[:, :, None]
            & (base[..., None] > 8)
            & (base[:, :, None] > 8)
            & (delta > 3)
            & (delta.swapaxes(-1, -2) > 3)
        )
        scores = np.where(use, both, 0)
        for n, t, j in zip(*np.where(scores.max(-1) > 12)):
            b = scores[n, t, j].argmax()
            if j >= b or scores[n, t, b].argmax() != j:
                continue
            if changed[n, t : t + width + 2, [j, b]].any():
                continue
            section = slice(t + 1, t + width + 1)
            a[n, section, [j, b]] = a[n, section, [b, j]]
            changed[n, section, [j, b]] = True
    return a, changed


def joint34(pack, prior):
    p, sd, z, quick, x, w = pack
    revised, scale = revise(pack, prior)
    # Preserve the direct path where disagreement comes from old identity.
    disagree = norm(prior - p)
    mix = np.where(disagree > 4, 0.16, 0.52)
    avg = p + (revised - p) * mix[..., None]
    q, changed = exchange(avg, z)
    return q.astype("f"), np.sqrt(0.5 * (sd**2 + scale**2)), changed


def group(z):
    return np.where(z["edge"], 3, np.searchsorted([6, 24], z["gap"]))


def test():
    x = np.zeros((1, 40, 10, 2), "f")
    x[0, :, :, 0] = np.arange(10) * 7 + 10
    y = x.copy()
    y[0, 12:16, [1, 2]] = x[0, 12:16, [2, 1]]
    hot = dict(near=np.zeros(x.shape[:-1]))
    a, c = exchange(y, hot)
    assert c.sum() == 8 and np.array_equal(a, x)
    assert not exchange(x, hot)[1].any()
    assert not exchange(y, dict(near=hot["near"] + 10))[1].any()
    print(
        "Injected identity exchange, clean and unanchored controls passed", flush=True
    )


if __name__ == "__main__":
    test()
