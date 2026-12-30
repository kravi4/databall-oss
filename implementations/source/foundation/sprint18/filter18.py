from fit18 import *


@t.no_grad()
def ensemble(f, q, name):
    rows = []
    for s in seeds:
        net = React()
        net.load_state_dict(t.load(K / f"{name}{s}.pt"))
        rows.append(net.eval()(f, q))
    return [t.stack(z).mean(0) for z in zip(*rows)]


def particles(p, e, w, q, alarm=True):
    n = len(p)
    m = 24
    r = t.arange(n)[:, None]
    g = t.Generator().manual_seed(18047)

    def uniform():
        return t.rand(n, m, generator=g)

    def pick(i):
        return (w[:, i, None].cumsum(-1) < uniform()[..., None]).sum(-1).clamp_max(4)

    b = pick(0)
    x = q[r, 0, b]
    wt = t.ones(n, m) / m
    root = t.arange(m).expand(n, -1)
    tracks = []
    means = []
    lag = []
    ess = []
    alive = []
    for i in range(40):
        u = e[:, max(0, i - 2), 7].sigmoid()[:, None] if alarm else t.zeros(n, 1)
        b = t.where(uniform() < (0.025 + 0.35 * u), pick(i), b)
        proposal = q[r, i, b]
        x = (
            0.38 * x
            + 0.62 * proposal
            + (0.12 + 0.42 * u[..., None]) * t.randn(n, m, 2, generator=g)
        )
        loglike = -((x - p[:, i, None]).square().sum(-1)) / (2 * (3 + 7 * u) ** 2)
        wt = (wt.clamp_min(1e-20).log() + loglike).softmax(1)
        effective = 1 / wt.square().sum(1)
        ess.append(effective)
        tracks.append(x)
        buf = t.stack(tracks, 2)
        means.append((wt[..., None] * x).sum(1))
        if i >= 5:
            lag.append((wt[..., None] * tracks[i - 5]).sum(1))
        inds = (
            ((t.arange(m) + uniform()[:, :1])[:, :, None] / m > wt.cumsum(1)[:, None])
            .sum(2)
            .clamp_max(m - 1)
        )
        low = effective < m * 0.55
        inds = t.where(low[:, None], inds, t.arange(m))
        root = root[r, inds]
        b = b[r, inds]
        x = x[r, inds]
        wt = t.where(low[:, None], 1 / m, wt)
        tracks = list(buf[r, inds].unbind(2))
        alive.append((root.sort(1).values.diff(dim=1) != 0).sum(1) + 1)
    paths = t.stack(tracks, 2)
    smooth = (wt[:, :, None, None] * paths).sum(1)
    return (
        t.stack(means, 1),
        t.cat([t.stack(lag, 1), smooth[:, -5:]], 1),
        smooth,
        paths,
        wt,
        t.stack(ess, 1),
        t.stack(alive, 1),
    )


def run(y, j, base):
    f, q = features(y, j)
    models = {
        a: ensemble(f, q, a) for a in ["refit", "robust", "tail", "mine", "adaptive"]
    }
    p, e, w, l = models["adaptive"]
    tic = time.monotonic()
    causal, lag, back, paths, wt, ess, alive = particles(p, e, w, q)
    cost = time.monotonic() - tic
    noalert = particles(p, e, w, q, False)[0]
    preds = {a: v[0] for a, v in models.items()}
    preds.update(causal=causal, lag=lag, back=back, noalert=noalert)
    # Shared graph. D enables learned switch correction, E enables backward smoothing.
    for arm in [
        "none",
        "B",
        "C",
        "D",
        "E",
        "F",
        "BC",
        "BCD",
        "BCDE",
        "BCDEF",
        "CDEF",
        "BDEF",
        "BCEF",
        "BCDF",
    ]:
        s = "" if arm == "none" else arm[:4] if arm == "BCDEonly" else arm
        a, evt, weights, logit = models["adaptive" if "F" in s else "refit"]
        z = a
        if "C" in s:
            if "F" in s and "B" in s:
                z = back if "E" in s else causal
            else:
                pf = particles(a, evt, weights, q, "B" in s)
                z = pf[2 if "E" in s else 0]
            z = 0.36 * z + 0.64 * a
        if "D" in s:
            alt = (logit.softmax(2)[..., None] * q).sum(2)
            z = z + t.where(
                (j >= 5)[:, None, None],
                0.35 * evt[:, :, :6].softmax(-1)[:, :, 2:5].sum(-1, True) * (alt - z),
                0.0,
            )
        if "E" in s:
            z = 0.68 * z + 0.32 * F.avg_pool1d(
                F.pad(z.transpose(1, 2), (3, 3), mode="replicate"), 7, 1
            ).transpose(1, 2)
        gain = 0.12 + 0.42 * evt[:, :, 7:].sigmoid() if "B" in s else 0.12
        preds[arm] = project(z + gain * (base - z), y, j)
    return preds, (e, l, paths, wt, ess, alive, cost)
