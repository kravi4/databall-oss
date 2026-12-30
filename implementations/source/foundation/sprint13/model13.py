from paths import *
from functools import lru_cache

six = "ABCDEF"
arms = list(
    dict.fromkeys(
        [
            "base",
            *six,
            *[six[:i] for i in range(2, 7)],
            *[six.replace(c, "") for c in six],
            "ABDEFmax",
            "ABDEFtail",
            "ABDEFsoft",
        ]
    )
)


@lru_cache(None)
def load(i):
    x, j, state = panel(i)
    return *t.load(R / f"plus{i}.pt"), at(x, j), state


def source(i, s):
    f, o, p, std, g, l, q, w, y, state = load(i)
    b = (t.load(R / f"base{i}-{s}.pt") - center) * g[:, None]
    return f, o, p, std, g, l, b, (y - center) * g[:, None], state


def ridge(a, b, pen=40):
    a = a.flatten(0, 1)
    b = b.flatten(0, 1)
    return t.linalg.solve(a.T @ a + pen * t.eye(a.shape[-1]), a.T @ b)


def shift(a, k):
    return a[:, (t.arange(40) + k).clip(0, 39)]


def design13(data, weights):
    f, o, p, std, g, l, b, y, state = data
    train = weights is None
    if train:
        weights = {}
    # coupling and angle features plus prior conditioned only on inferred role and transition
    slot = l + 10 * (f[:, 0, 6].abs() > 0.44).long()
    if train:
        weights["prior"] = t.stack([y[slot == k].mean(0) for k in range(20)])
    prior = weights["prior"][slot]
    one = t.ones_like(f[:, :, :1])
    # linear innovations to six latent state probabilities, with persistence
    z = t.cat(
        [
            one,
            f[:, :, 6:10],
            f[:, :, 26:],
            shift(f[:, :, 27:], 4) - shift(f[:, :, 27:], -4),
        ],
        2,
    )
    if train:
        weights["dyn"] = ridge(z, state)
        weights["trans"] = ridge(state[:, :-1], state[:, 1:], 1)
    emission = (z @ weights["dyn"]).clamp(0, 1)
    chain = [emission[:, 0]]
    for v in emission.unbind(1)[1:]:
        chain.append((0.6 * v + 0.4 * chain[-1] @ weights["trans"]).clamp(0, 1))
    h = t.stack(chain, 1)
    base = t.cat([one, b / 30, b.diff(dim=1, prepend=b[:, :1]) / 3, f[:, :, 26:27]], 2)
    dist = (b - o).norm(dim=-1, keepdim=True)
    a = t.cat(
        [
            f[:, :, :10],
            (b - o) / 12,
            dist / 12,
            (prior - b) / 10,
            ((o - prior).norm(dim=-1, keepdim=True) / 10),
        ],
        2,
    )
    if train:
        # empirical reliability of initial opponent and spatial prior
        weights["rel"] = ridge(
            t.cat([one, a], 2),
            t.cat(
                [((u - y).norm(dim=-1, keepdim=True) < 5).float() for u in (o, prior)],
                2,
            ),
        )
    rel = (t.cat([one, a], 2) @ weights["rel"]).softmax(-1)
    mix = o * rel[:, :, :1] + prior * rel[:, :, 1:]
    A = t.cat([a, (mix - b) / 8, (shift(o, 2) - shift(o, -2)) / 10, rel], 2)
    B = t.cat([(p - b) / 6, std / 4, (shift(p, 3) - shift(p, -3)) / 12], 2)
    D = t.cat([h, h - shift(h, -3), h * (b - o).norm(dim=-1, keepdim=True) / 10], 2)
    E = t.cat(
        [
            (shift(b, 2) + shift(b, -2) - 2 * b) / 3,
            (shift(b, 5) - shift(b, -5)) / 13,
            b - b.mean(1, keepdim=True),
        ],
        2,
    )
    E[:, :, -2:] /= 15
    # separate role-conditioned expert coefficients
    return [v.clamp(-3, 3) for v in (base, A, B, D, E)], h, weights


def head(data, ds, arm, coef=None):
    f, o, p, std, g, l, b, y, state = data
    base, A, B, D, E = ds
    blocks = [base]
    for c, v in zip("ABDE", (A, B, D, E)):
        if c in arm:
            blocks.append(v)
    z = t.cat(blocks, 2)
    if coef is None:
        coef = t.stack([ridge(z[l == k], (y - b)[l == k], 100) for k in range(10)])
    pred = b + t.bmm(z, coef[l]).clamp(-8, 8)
    if "E" in arm:
        # higher disagreement causes retrospective smoothing
        gate = ((pred - b).norm(dim=-1, keepdim=True) / 6).clamp(0.1, 0.75)
        pred = pred + gate * ((shift(pred, 1) + shift(pred, -1)) * 0.5 - pred)
    return pred, coef, z


def tune(z, data, c, arm):
    _, o, _, _, _, l, b, y, _ = data
    par = nn.Parameter(c.clone())
    opt = t.optim.Adam([par], lr=0.028)
    for h in t.randperm(len(b)).split(192):
        q = b[h] + t.bmm(z[h], par[l[h]]).clamp(-8, 8)
        d = (q - y[h]).norm(dim=-1)
        loss = d.square().mean()
        if "C" in arm or arm.endswith("max"):
            loss = loss + 0.65 * 0.5 * t.logsumexp(d / 0.5, 1).mean()
        if "C" in arm or arm.endswith("tail"):
            loss = loss + 0.65 * d.topk(4).values.mean()
        if "C" in arm or arm.endswith("soft"):
            loss = loss + 3 * ((d.amax(1) - 5) / 0.65).sigmoid().mean()
        loss = loss + 0.2 * (
            (q.diff(dim=1).norm(dim=-1) - 3.6).relu().square().mean()
            + (1.5 - (q - o[h]).norm(dim=-1)).relu().square().mean()
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([par], 1, error_if_nonfinite=True)
        opt.step()
    return par.detach()


def fit13(s):
    t.manual_seed(s)
    a = source(0, s)
    hard = source(1, s)
    # mine challenging training cases only
    ids = (hard[6] - hard[7]).norm(dim=-1).amax(1).topk(1200).indices
    out = {"mined": ids}
    for adv in [False, True]:
        data = [t.cat([u[:6000], v[ids]]) for u, v in zip(a, hard)] if adv else a
        ds, h, w = design13(data, None)
        out[adv] = w
        for arm in arms:
            if ("F" in arm) != adv:
                continue
            _, c, z = head(data, ds, arm)
            if "C" in arm or arm.endswith(("soft", "tail", "max")):
                c = tune(z, data, c, arm)
            assert t.isfinite(c).all()
            out[arm] = c
    t.save(out, R / f"plushead{s}.pt")
    print(s, len(arms), flush=True)


if __name__ == "__main__":
    for s in seeds:
        fit13(s)
