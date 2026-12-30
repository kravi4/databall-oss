from learn20 import *


def reconstruct(y, j, prob, act, lag=39, arm="BCE"):
    off = j < 5
    n = len(j)
    opp = t.where(off[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
    rim = t.stack(
        [t.where(opp[..., 0].mean(2) > 47, 88.75, 5.25), t.full((n, 40), 25.0)], 2
    )
    d = rim[:, :, None] - opp
    q = (
        opp
        + 3
        * d
        / dist(d).clamp_min(1)[..., None]
        * t.where(off, -1.0, 1.0)[:, None, None, None]
    )
    r = t.arange(n)
    if "B" in arm:
        w = t.where(
            off[:, None, None], prob.transpose(2, 3)[r, :, j % 5], prob[r, :, j % 5, :5]
        )
    else:
        own = t.where(off[:, None, None, None], y[:, :, :5], y[:, :, 5:10])
        w = (
            dist(q[:, :, :, None] - own[:, :, None])
            .masked_fill((j % 5)[:, None, None, None] == t.arange(5), 100)
            .amin(3)
            .softmax(2)
        )
    w = w / w.sum(2, True).clamp_min(1e-9)
    if "E" in arm:
        k = t.arange(40)
        kernel = (
            (-0.1 * (k[:, None] - k).abs().float())
            .masked_fill(k > k[:, None] + lag, -t.inf)
            .softmax(1)
        )
        w = 0.3 * w + 0.7 * (kernel @ w)
    if "C" in arm:
        change = act.softmax(2)[:, :, 1:5].sum(2, True)
        prior = w.cumsum(1) / t.arange(1, 41)[None, :, None]
        w = w + 0.6 * change * (prior - w)
    w = w.pow(1.8)
    w = w / w.sum(2, True)
    return clip((w[..., None] * q).sum(2))


def descriptors(y, j, a, b, p):
    v = dist(y[:, :, :10].diff(dim=1))
    delta = dist(a - b)
    return t.stack(
        [
            v.mean((1, 2)),
            v.std((1, 2)),
            v.amax((1, 2)),
            dist(y[:, :, 10].diff(dim=1)).mean(1),
            delta.mean(1),
            delta.amax(1),
            dist(a - p).mean(1),
            dist(b - p).mean(1),
            dist(a.diff(dim=1)).mean(1),
            dist(b.diff(dim=1)).mean(1),
            (j < 5).float(),
        ],
        1,
    )


@t.no_grad()
def controls(y, j):
    return infer(y, j)[0][full], estimate(y, j, ["all"])["all"]


@t.no_grad()
def compute(y, j, a, b):
    P, A = classify(y, j)
    d = {}
    for lag, label in [(0, "causal"), (5, "lag")]:
        d[label] = reconstruct(y, j, *classify(y, j, lag), lag)
    static = classify(y, j, 39, False)
    for k in ["B", "C", "E", "BC", "BCE", "BE", "CE", "none"]:
        d[k] = reconstruct(y, j, *((P, A) if "E" in k else static), arm=k)
    return d, P, A


def fit():
    x, j, *_ = exposed()
    sets = [read14(k)[:2] for k in ["val", "valB"]] + [(x[900:], j[900:])]
    x, j = [t.cat([v[:180] for v in part]) for part in zip(*sets)]
    y = observed(x, j, 0)[0]
    a, b = controls(y, j)
    v = compute(y, j, a, b)[0]["BCE"]
    f = descriptors(y, j, a, b, v)
    mu = f.mean(0)
    sd = f.std(0).clamp_min(0.001)
    z = t.cat([(f - mu) / sd, t.ones(len(f), 1)], 1)
    scores = t.stack(
        [dist(at(x, j) - p).square().mean(1).log1p() for p in [a, b, v]], 1
    )
    beta = t.linalg.solve(z.T @ z + 20 * t.eye(z.size(1)), z.T @ scores)
    t.save((mu, sd, beta), M / "route.pt")
    print(len(j), scores.mean(0))


@t.no_grad()
def predict(y, j, a, b):
    d, P, A = compute(y, j, a, b)
    mu, sd, beta = t.load(M / "route.pt")
    for k in ["none", "B", "C", "E", "BC", "BE", "CE", "BCE"]:
        f = descriptors(y, j, a, b, d[k])
        z = t.cat([(f - mu) / sd, t.ones(len(f), 1)], 1)
        w = (-3 * z @ beta).softmax(1)
        d["all" if k == "BCE" else ("F" if k == "none" else k + "F")] = clip(
            (w[:, :, None, None] * t.stack([a, b, d[k]], 1)).sum(1)
        )
    return d, P, A, w


if __name__ == "__main__":
    fit()
