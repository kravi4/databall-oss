from refits import *


# Joint residual diffusion, observation mask true at gaps
def anchor14(y, m):
    n = len(y)
    r = t.arange(n)
    visible = ~m[:, :, :10]
    avg = y[:, :, :10].sum(2) / visible.sum(2).clamp_min(1)[..., None]
    # interpolate from available points and use set center for empty histories
    ix = t.arange(40)[None, :, None]
    left = t.where(m, -1, ix).cummax(1).values
    right = t.where(m, 40, ix).flip(1).cummin(1).values.flip(1)
    a = y.gather(1, left.clamp_min(0)[..., None].expand_as(y))
    b = y.gather(1, right.clamp_max(39)[..., None].expand_as(y))
    f = ((ix - left) / (right - left).clamp_min(1))[..., None]
    p = t.where(
        (left < 0)[..., None], b, t.where((right >= 40)[..., None], a, a + f * (b - a))
    )
    return t.where(((left < 0) & (right >= 40))[..., None], avg[:, :, None], p)


def physical(p, y, m):
    p = t.minimum(p.clamp_min(0), t.tensor([94.0, 50.0]))
    for _ in range(2):
        p = t.where(m[..., None], p * 0.5 + 0.25 * (shift(p, 1) + shift(p, -1)), y)
    seq = [p[:, 0]]
    for h in range(1, 40):
        v = p[:, h] - seq[-1]
        seq.append(
            t.where(
                m[:, h, :, None],
                seq[-1] + v * (3.6 / v.norm(dim=-1, keepdim=True).clamp_min(3.6)),
                y[:, h],
            )
        )
    return t.stack(seq, 1)


def context(y, m, a):
    n = len(y)
    v = ~m[:, :, :10]
    mean = y[:, :, :10].sum(2) / v.sum(2).clamp_min(1)[..., None]

    def sides(k):
        return (
            y[:, :, k : k + 5].sum(2)
            / v[:, :, k : k + 5].sum(2).clamp_min(1)[..., None]
        )

    d = t.cat([mean, sides(0), sides(5), y[:, :, 10]], 2)
    # hidden target rows only, coupled via shared residual mean and repulsion
    r, j = t.where(m.any(1))
    side = (j >= 5).float()[:, None, None].expand(-1, 40, -1)
    ob = y[r, :, :10]
    dist = (a[r, :, j][:, :, None] - ob).norm(dim=-1).masked_fill(~v[r], 1e4)
    closest = ob.gather(2, dist.argmin(2)[:, :, None, None].expand(-1, -1, 1, 2))[
        :, :, 0
    ]
    features = t.cat(
        [
            (d[r] - center.repeat(4)) / 30,
            (a[r, :, j] - center) / 30,
            (closest - a[r, :, j]) / 15,
            side,
            m[r, :, j, None].float(),
            t.linspace(-1, 1, 40)[None, :, None].expand(len(r), -1, -1),
        ],
        2,
    )
    return features, r, j


class Denoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2)
        )

    def forward(self, x, c, r, n, tau):
        pooled = (
            t.zeros(n, 40, 2).index_add_(0, r, x)
            / t.bincount(r, minlength=n).clamp_min(1)[:, None, None]
        )
        u = 0.5 * (shift(x, 1) + shift(x, -1))
        return self.net(t.cat([x, u, pooled[r], c, tau.expand(-1, 40, 1)], 2))


alpha = t.tensor([1.0, 0.93, 0.76, 0.48, 0.22, 0.08, 0.01])


def masks(x, j, k):
    return (
        (t.arange(11)[None, None, :] < 10)
        & (((t.arange(11)[None, None, :] - j[:, None, None]) % 10) < k)
        & t.ones(len(x), 40, 1, dtype=t.bool)
    )


def fitdiff(x, j, s, tag):
    t.manual_seed(s)
    net = Denoise()
    if tag == "mixed":
        net.load_state_dict(t.load(T / f"orig{s}.pt"))
    opt = t.optim.AdamW(net.parameters(), lr=0.005)
    for epoch in range(4):
        for q in t.randperm(len(x)).split(128):
            xx = x[q]
            m = masks(xx, (j[q] + epoch) % 10, 1 + epoch % 3)
            m[::3, :8] = False
            m[::3, 32:] = False
            y = xx.masked_fill(m[..., None], 0)
            a = anchor14(y, m)
            c, r, l = context(y, m, a)
            z = (xx[r, :, l] - a[r, :, l]) / 12
            u = alpha[t.randint(1, 7, (len(y),))][r, None, None]
            eps = t.randn_like(z)
            mask = m[r, :, l, None]
            pred = net((u.sqrt() * z + (1 - u).sqrt() * eps) * mask, c, r, len(xx), u)
            loss = (pred - eps)[mask[:, :, 0]].square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    t.save(net.state_dict(), T / f"{tag}{s}.pt")
    print(s, tag, float(loss.detach()), flush=True)


@t.no_grad()
def sample14(y, m, a, s, tag, draws=4):
    net = Denoise()
    net.load_state_dict(t.load(T / f"{tag}{s}.pt"))
    c, r, j = context(y, m, a)
    mask = m[r, :, j, None]
    gen = t.Generator().manual_seed(4300 + s)
    samples = []
    for d in range(draws):
        z = t.randn(len(r), 40, 2, generator=gen) * mask
        for step in range(6, 0, -1):
            u = alpha[step]
            v = alpha[step - 1]
            eps = net(z, c, r, len(y), u.expand(len(r), 1, 1))
            clean = ((z - (1 - u).sqrt() * eps) / u.sqrt()).clamp(-3, 3)
            z = (v.sqrt() * clean + (1 - v).sqrt() * eps) * mask
        p = a.clone()
        p[r, :, j] += 12 * z
        p = physical(p, y, m)
        assert t.equal(p[~m], y[~m]) and t.isfinite(p).all()
        samples.append(p)
    return t.stack(samples)


if __name__ == "__main__":
    for s in seeds:
        for tag, name in [("orig", "fit"), ("mixed", "trainB")]:
            x, j, _ = read14(name)
            fitdiff(x, j, s, tag)
