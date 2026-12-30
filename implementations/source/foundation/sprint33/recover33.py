"""Mixture of paths with distinct interior and endpoint priors."""

from learn33 import *


def route33(z):
    x = features(z)
    return select(
        z, x, stack_weights("rank"), json.load(open("evidence/tune.json"))["choice"]
    )


def mixture(z, base, settings):
    # candidate 0 holds the selected prediction. 1-3 are the linear,
    # slope and matchup bridges. Confidence shrinks toward interpolation
    # inside long gaps and toward guided backward/forward propagation at ends.
    line, slope, rel = z["modes"]
    gap = z["gap"]
    edge = z["edge"]
    boundary = edge | (np.minimum(ticks, 200 - ticks)[None, :, None] < 25)
    distance = norm(slope - base)
    unreliable = (gap >= 12) | (distance > 2.0)
    # Dynamics uncertainty grows with unsupported distance to a sighting
    u = (z["near"] / 22).clip(0, 1)
    mass = np.where(boundary, settings[1], settings[0])
    mass = np.where(unreliable, mass, 0.45 * mass)
    bend = np.where(edge, 0.87, 0.68 - 0.25 * u)
    relational = 0.05 + 0.18 * u
    coeff = np.stack(
        [
            1 - mass,
            mass * (1 - bend) * (1 - relational),
            mass * bend * (1 - relational),
            mass * relational,
        ]
    )
    modes = np.stack([base, line, slope, rel])
    mean = np.sum(coeff[..., None] * modes, axis=0)
    var = (coeff * norm(modes - mean) ** 2).sum(0) + (
        0.4 + 0.12 * z["near"].clip(0, 40)
    ) ** 2
    return mean.astype("f"), np.sqrt(var), boundary, coeff


def calibrate():
    # Evaluate only S development selections. Split 900:990 for mixture
    # choices, 990:1050 for marginal radius scale, 1050:1200 for checks.
    y = np.load(S / "S.npy", mmap_mode="r")
    dev = []
    for i in range(900, 1200, 30):
        z = dict(np.load(R / f"dev{i}.npz"))
        r, q, p, sel = route33(z)
        dev.append((z, q, y[i : i + 30, grid + 50, :10]))

    def test(panel, c):
        err = []
        rat = []
        for z, q, t in panel:
            a, v, b, w = mixture(z, q, c)
            e = norm(a - t)
            err.append(e)
            rat.append(e / v)
        err = np.concatenate(err)
        return [
            float((err.max(1) <= 5).mean()),
            float((err <= 5).mean()),
            float(np.sqrt((err**2).mean())),
        ], np.concatenate(rat)

    scores = []
    for a in [0.35, 0.65, 0.85, 1.0]:
        for b in [0.35, 0.65, 0.85, 1.0]:
            stats, _ = test(dev[:3], [a, b])
            scores.append([[a, b], stats])
    choice = max(scores, key=lambda s: s[1][0] + 0.5 * s[1][1] - 0.02 * s[1][2])[0]
    _, rat = test(dev[3:5], choice)
    scale = np.quantile(rat, 0.90, method="higher")
    stats, rat = test(dev[5:], choice)
    write(
        "bridge",
        dict(
            choice=choice,
            scale=scale,
            validation=scores,
            diagnostic=stats,
            coverage=(rat <= scale).mean(),
        ),
    )
    print(choice, scale, stats, flush=True)


def causal(raw, digit, h):
    # Only independent frame camera measurements through the preceding tick.
    a = old.observations(raw, None, old.smooth(h), True)
    x, w = choose(a, digit[..., :5], 0.60)
    last = np.maximum.accumulate(
        np.where(w > 0, np.arange(201)[None, :, None], -1), axis=1
    )[:, grid // 2]
    loc = np.take_along_axis(x, last.clip(0)[..., None], 1)
    return np.where((last >= 0)[..., None], loc, [70.5, 25]).astype("f")


def predict33(z):
    r, q, p, j = route33(z)
    params = json.load(open("evidence/bridge.json"))
    c = params["choice"]
    full, sd, edge, weight = mixture(z, q, c)
    quick = z["bank"][1]
    out = dict(
        Direct=quick,
        Rank=r,
        Selective=q,
        Interior=np.where(edge[..., None], q, full),
        Boundary=np.where(edge[..., None], full, q),
        Ungated=mixture(z, r, c)[0],
        Local=mixture(z, quick, c)[0],
        Full=full,
    )
    assert np.allclose(weight.sum(0), 1) and weight.min() >= 0
    assert all(x.shape == q.shape and np.isfinite(x).all() for x in out.values())
    return dict(**out, prob=p, selected=j, radius=sd * params["scale"])


if __name__ == "__main__":
    calibrate()
