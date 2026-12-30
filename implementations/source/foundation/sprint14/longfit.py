from observe import *


# One erased track. Aligned roster channels and an explicit probability for each opponent and the ball.
def encode(y, j):
    r = t.arange(len(y))
    hidden = t.arange(11) == j[:, None]
    z, order, sg = canonical(y.masked_fill(hidden[:, None, :, None], 0), hidden)
    ix = order.argsort()[r, j]
    z = (z - center).masked_fill((j[:, None] == order)[:, None, :, None], 0)
    side = (j >= 5)[:, None, None, None]
    opp = t.where(side, z[:, :, :5], z[:, :, 5:10])
    paired = z[r, :, (ix + 5) % 10]
    ball = z[:, :, 10]
    # Initial estimate from opponent translated towards missing player's team
    guess = paired[:, 0].clone()
    guess[:, 0] += t.where(j >= 5, 1, -1) * t.where(ball[:, 0, 0].abs() > 15, 10.4, 4.0)
    prior = guess[:, None].expand(-1, 40, -1)
    rel = F.one_hot(ix, 10).float()[:, None].expand(-1, 40, -1)
    time = t.linspace(-1, 1, 40)[None, :, None].expand(len(y), -1, -1)
    d = z.diff(dim=1, prepend=z[:, :1])
    f = t.cat(
        [
            z.flatten(2) / 32,
            d.flatten(2).clamp(-4, 4) / 4,
            paired / 25,
            prior / 25,
            rel,
            time,
        ],
        2,
    )
    return f, t.cat([opp, ball[:, :, None], prior[:, :, None]], 2), sg


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(59, 64)
        self.layers = nn.ModuleList([nn.Linear(64 * 3, 64) for k in range(4)])
        self.read = nn.Linear(64, 9)

    def forward(self, f, pts, g):
        h = F.silu(self.emb(f))
        for k, op in zip((1, 2, 4, 8), self.layers):
            h = h + F.silu(op(t.cat([shift(h, -k), h, shift(h, k)], 2)))
        a = self.read(h)
        return (
            (a[:, :, :7].softmax(-1)[:, :, :, None] * pts).sum(2) + a[:, :, 7:] * 5
        ) * g[:, None] + center


@t.no_grad()
def expert(y, j):
    x = list(
        map(t.cat, zip(*[encode(y[r], j[r]) for r in t.arange(len(y)).split(200)]))
    )
    out = []
    for s in seeds:
        net = Expert()
        net.load_state_dict(t.load(T / f"long{s}.pt"))
        out.append(
            t.cat([net(*[f[r] for f in x]) for r in t.arange(len(y)).split(200)])
        )
    return t.stack(out).mean(0)


if __name__ == "__main__":
    x = t.cat(
        [read14("fit")[0], t.tensor(np.load(R / "adapt.npy")), panel(0)[0][:1800]]
    )
    # random erasure changes each epoch, train on trajectory variants only
    for seed in seeds:
        t.manual_seed(seed)
        net = Expert()
        net.load_state_dict(t.load(T / f"role{seed}.pt"))
        opt = t.optim.AdamW(net.parameters(), lr=0.001)
        for k in range(16):
            if k == 8:
                opt.param_groups[0]["lr"] = 0.0004
            j = t.randint(10, (len(x),))
            for h in t.randperm(len(x)).split(192):
                f = encode(x[h], j[h])
                q = net(*f)
                e = q - at(x[h], j[h])
                d = e.norm(dim=-1)
                loss = (
                    d.square().mean()
                    + 1.5 * d.topk(4).values.mean()
                    + 0.25 * e.diff(dim=1).square().mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
                opt.step()
            print(seed, k, loss.detach().item(), flush=True)
        t.save(net.state_dict(), T / f"long{seed}.pt")
