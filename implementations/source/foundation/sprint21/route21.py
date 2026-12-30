from identity21 import *


@t.no_grad()
def frozen(y, j):
    a, b = controls(y, j)
    return a, b, predict(y, j, a, b)[0]["all"]


def build(y, j, abc, P, A, arm):
    a, b, c = abc
    f, q, g, *_ = geometry(y, j)
    early = f[:, :6, :, 10].mean(1)
    late = f[:, -6:, :, 10].mean(1)
    w = (early + late) / 2

    def lift(v):
        return (v[..., None] * q).sum(2) * g[:, None] + t.tensor([47.0, 25.0])

    v = (w.clamp_min(1e-6).log() * 2).softmax(1)
    d = lift(v[:, None])
    onset = A.softmax(2)[:, :, 3:4]
    if "C" in arm:
        # preserve the pre-switch counterpart for uncovered attackers; vote with new geometry on defense
        local = lift(f[..., 10].clamp_min(1e-6).log().mul(2).softmax(2))
        d = d + 0.42 * onset * t.where((j < 5)[:, None, None], a - d, local - d)
    if "D" in arm:
        null = P[:, :, :, 5].amax(2, True)
        collision = (P[..., :5].sum(2).amax(2, True) - 1).relu().clamp_max(1)
        d = d + 0.45 * (null + collision).clamp_max(1) * (b - d)
    z = t.stack([a, b, c, clip(d)], 1)
    feat = t.cat(
        [
            descriptors(y, j, a, b, c),
            onset.mean(1) if "C" in arm else onset.mean(1) * 0,
            P[..., 5].amax(2).mean(1, True) if "D" in arm else onset.mean(1) * 0,
            v.amax(1, True),
            dist(d - c).mean(1, True),
        ],
        1,
    )
    return z, feat


def gate():
    return nn.Sequential(nn.Linear(15, 16), nn.SiLU(), nn.Linear(16, 4))


def train():
    x, j, *_ = data()
    x = x[950:]
    j = j[950:]
    y = observed(x, j, 0)[0]
    a = at(x, j)
    with np.load(M / "Hpred.npz") as v:
        abc = [t.tensor(v[k][950:]) for k in ["prior", "old", "all"]]
    paths, f = build(y, j, abc, *state(y, j), "CD")
    mu = f.mean(0)
    sd = f.std(0).clamp_min(0.05)
    feat = (f - mu) / sd
    distract = part(y, j < 5)
    valid = t.arange(5) != j[:, None] % 5
    for s in seeds:
        t.manual_seed(s)
        model = gate()
        opt = t.optim.AdamW(model.parameters(), lr=0.015)
        for epoch in range(60):
            w = model(feat).softmax(1)
            p = (w[:, :, None, None] * paths).sum(1)
            err = dist(p - a)
            u = err.square().mean(1)
            nearest = (
                dist(p[:, :, None] - distract).masked_fill(~valid[:, None], 100).amin(2)
            )
            ident = F.softplus(err - nearest + 1).mean()
            peak = (err * 2).logsumexp(1) / 2
            loss = (
                u.mean()
                + peak.mean()
                + 0.1 * u.topk(25).values.mean()
                + ident
                + 12 * ((err.amax(1) - 5) * 2).sigmoid().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(s, float(loss.detach()))
        t.save((model.state_dict(), mu, sd), N / f"gate{s}.pt")


@t.no_grad()
def route(y, j, abc):
    P, A = state(y, j)
    net = gate()
    out = {}
    for arm in ["none", "C", "D", "CD"]:
        paths, f = build(y, j, abc, P, A, arm)
        weights = []
        for s in seeds:
            par, mu, sd = t.load(N / f"gate{s}.pt")
            net.load_state_dict(par)
            weights.append(net(((f - mu) / sd).clamp(-3, 3)).softmax(1))
        w = t.stack(weights).mean(0)
        out[arm] = paths[:, 3]
        out[{"none": "F", "C": "CF", "D": "DF", "CD": "all"}[arm]] = clip(
            (paths * w[:, :, None, None]).sum(1)
        )
    return out, P, A, w


if __name__ == "__main__":
    train()
