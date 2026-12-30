from learn21 import *


def part(z, left):
    return t.where(left[:, None, None, None], z[:, :, :5], z[:, :, 5:10])


def profile(z):
    v = z.diff(dim=1)
    return t.cat(
        [
            z.mean(1) / 25,
            z.std(1) / 8,
            dist(v).mean(1)[..., None],
            dist(v.diff(dim=1)).mean(1)[..., None],
        ],
        2,
    )


def options(y, slots, pre, hist):
    n = len(y)
    left = slots[:, 0] < 5
    opp = part(y, ~left)
    own = part(y, left)
    rim = t.stack(
        [t.where(opp[..., 0].mean(2) > 47, 88.75, 5.25), t.full((n, 40), 25.0)], 2
    )
    delta = rim[:, :, None] - opp
    q = (
        opp
        + delta
        / dist(delta).clamp_min(1)[..., None]
        * t.where(left, -3.0, 3.0)[:, None, None, None]
    )
    valid = ~((slots % 5)[:, :, None] == t.arange(5)).any(1)
    d = dist(q[:, :, :, None] - own[:, :, None])
    spacing = d.masked_fill(~valid[:, None, None], 40).amin(3)
    f = [
        d.mean(1) * valid[:, None] / 10,
        d[:, :6].mean(1) * valid[:, None] / 10,
        valid[:, None].expand(-1, 5, -1).float(),
        spacing.mean(1)[:, :, None].expand(-1, -1, 5) / 10,
    ]
    if pre is not None:
        anchor = part(pre, left)
        f.extend(
            [
                dist(q[:, 0, :, None] - anchor[:, None, -1]) / 10,
                dist(
                    q[:, 1, :, None]
                    - q[:, 0, :, None]
                    - anchor[:, None, -1]
                    + anchor[:, None, -2]
                )
                / 3,
                dist(profile(q)[:, :, None] - profile(anchor)[:, None]),
                dist(part(pre, ~left)[:, :, :, None] - anchor[:, :, None]).mean(1) / 10,
            ]
        )
    else:
        f.extend([t.zeros_like(f[0])] * 4)
    if hist is not None:
        past = hist.flatten(1, 2)
        ref = part(past, left)
        f.extend(
            [
                dist(profile(q)[:, :, None] - profile(ref)[:, None]),
                dist(part(past, ~left)[:, :, :, None] - ref[:, :, None]).mean(1) / 10,
            ]
        )
    else:
        f.extend([t.zeros_like(f[0])] * 2)
    return q, t.stack(f, 3)


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def forward(self, f):
        return self.net(f).squeeze(3)


def logits(v):
    perm = tinyperms(5)
    return sum(v[:, perm[:, i], i] for i in range(5))


def train():
    x, j, h = read14("trainB")
    X, _, _, _, ids, _ = data()
    rows = []
    for mode in range(4):
        n = 600
        z = (
            x[:n]
            if mode < 2
            else t.cat([X[:n, 8:], X[:n, -1:].expand(-1, 8, -1, -1)], 1)
        )
        for k in range(1, 6):
            slots = ids[:n, :k]
            y = z.clone()
            y.scatter_(2, slots[:, None, :, None].expand(-1, 40, -1, 2), 0.0)
            q, f = options(
                y, slots, X[:n, :8] if mode == 2 else None, h[:n] if mode == 1 else None
            )
            truth = part(z, slots[:, 0] < 5)
            cost = dist(q[:, :, :, None] - truth[:, :, None])
            loss = logits(cost.mean(1) + 3 * (cost > 5).float().mean(1))
            rows.append((f, (-loss / 3).softmax(1)))
    feats, probs = map(t.cat, zip(*rows))
    for seed in seeds:
        t.manual_seed(seed)
        net = Rank()
        opt = t.optim.AdamW(net.parameters(), lr=0.01)
        for epoch in range(5):
            for ix in t.randperm(len(feats)).split(240):
                loss = F.cross_entropy(logits(net(feats[ix])), probs[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(seed, float(loss.detach()))
        t.save(net.state_dict(), N / f"rank{seed}.pt")


@lru_cache(None)
def ranknet(s):
    m = Rank()
    m.load_state_dict(t.load(N / f"rank{s}.pt"))
    return m.eval()


@t.no_grad()
def propose(y, slots, pre=None, hist=None, learned=True):
    q, f = options(y, slots, pre, hist)
    v = (
        t.stack([ranknet(s)(f) for s in seeds]).mean(0)
        if learned
        else -5 * f[..., 0] - 8 * f[..., 4] - 3 * f[..., 9]
    )
    scores = logits(v)
    prob = scores.softmax(1)
    perm = tinyperms(5)
    order = scores.argsort(1, descending=True)
    paths = []
    missing = t.zeros(len(y), 11, dtype=t.bool).scatter_(1, slots, True)
    for i in range(8):
        ix = perm[order[:, i]].gather(1, slots % 5)
        p = gathertracks(q, ix)
        if pre is not None:
            anchor = gathertracks(pre, slots)[:, -1:]
            p = p + (anchor - p[:, :1]) * t.exp(-t.arange(40)[None, :, None, None] / 3)
        paths.append(separate(p, y, missing))
    return t.stack(paths, 1), prob, order


if __name__ == "__main__":
    train()
