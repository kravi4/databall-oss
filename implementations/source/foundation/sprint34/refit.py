"""Only exposed T. Never pass U records to fit."""

from joint34 import *


def bins(z):
    return np.where(z["edge"], 3, np.searchsorted([6, 24], z["gap"]))


def replay():
    z = np.load(T / "groups.npz")
    y = np.take_along_axis(
        np.load(T / "T.npy", mmap_mode="r")[:, grid + 50], z["ids"][:, None, :, None], 2
    )
    e = norm(np.load(T / "panel.npz")["Full"] - y)
    w = e.max((1, 2)) <= 5
    g = np.load(T / "strata.npz")["long"]
    drift = np.load(T / "drift.npz")["F"] > 3
    assert (w.sum(), g.sum(), w[g].sum(), drift.sum(), drift[:, :13].sum()) == (
        928,
        290,
        189,
        5010,
        1192,
    )
    stats = [
        w.mean() * 100,
        (e <= 5).mean() * 100,
        np.sqrt((e**2).mean()),
        100 * w[g].mean(),
        drift.mean() * 100,
        np.sort(e.max((1, 2)))[-120:].mean(),
    ]
    np.testing.assert_allclose(
        stats, [77.33, 98.67, 1.40, 65.17, 2.08, 11.28], atol=0.005
    )
    write("replay", dict(T=list(map(float, stats))))


if __name__ == "__main__":
    replay()
    target = np.load(T / "T.npy", mmap_mode="r")
    rows = []
    vals = []
    for i in range(900, 1200, 30):
        a, d, h, p, r, init, reset, both, cuts, a2, d2 = segment(T, i)
        pack = paths(a2, d2, both)
        full, sd, changed = joint34(pack, p)
        # Detections and estimated motion alone choose each conditioning group.
        g = bins(pack[2])
        truth = target[i : i + 30, grid + 50, :10]
        e = norm(full - truth)
        ev = target[i : i + 30, times + 50, :10]
        uv = diagnostic(T, i)[2]
        rows.append(np.stack([e, sd, g], -1))
        vals.append(
            [
                (norm(geo.project(m, uv) - ev).max(2) > 3).mean()
                for m in [h, init, reset, both]
            ]
            + [(norm(k - truth).max(1) <= 5).mean() for k in [p, pack[0], full]]
        )
        print(i, vals[-1], flush=True)

    def group(m):
        return np.concatenate(m).reshape(-1, 3).T

    e, s, g = group(rows[:5])
    factors = [np.quantile((e / s)[g == j], 0.9, method="higher") for j in range(4)]
    e, s, g = group(rows[5:])
    rad = s * np.array(factors)[g.astype(int)]
    assert np.isfinite(rad).all() and rad.min() > 0
    write(
        "calibrated",
        dict(
            scale=factors,
            diagnostic=np.mean(vals[5:], 0),
            coverage=(e <= rad).mean(),
            width=2 * rad.mean(),
        ),
    )
