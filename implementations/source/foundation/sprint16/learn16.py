import sys

sys.path.insert(0, "../sprint15")
from infer15 import *
from identity import metrics_id, gathertracks

V = Path(os.environ["V"])
t.set_num_threads(1)


def memory16(h, j):
    # long term roster profile plus recent interactions
    def align(a):
        v = a.clone()
        v[..., 0] = t.where(
            (a[:, :, :, :10, 0].mean((2, 3)) < 47)[:, :, None, None],
            94 - a[..., 0],
            a[..., 0],
        )
        return v

    z = align(h)
    return 0.7 * support(z, j) + 0.3 * support(z[:, -1:], j)


def labels(x, j):
    # proxy classes in source training only, priority handler, receiver, screen, cut, double move
    p = at(x, j)
    ball = x[:, :, 10]
    rim = p[:, :, 0].mean(1) > 47
    advance = (p[:, -1, 0] - p[:, 0, 0]) * t.where(rim, 1, -1)
    near = (p - ball).norm(dim=-1)
    return t.where(
        near[:, :6].mean(1) < 3,
        0,
        t.where(
            near[:, -6:].mean(1) < 3,
            1,
            t.where(near[:, 4:16].amin(1) < 6, 2, t.where(advance > 3, 3, 4)),
        ),
    )


class Intent(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.net = Net(s)
        self.net.load_state_dict(t.load(U / f"memory{s}.pt"))
        self.proj = nn.Sequential(nn.Linear(24, 16), nn.SiLU())
        self.act = nn.Linear(16, 5)
        self.goal = nn.Linear(21, 2)

    def forward(self, d, c=None):
        p, u = self.net(*d, c)
        z = self.proj(u)
        a = self.act(z)
        dest = p[:, -1] + self.goal(t.cat([z, a.softmax(1)], 1)) * 4
        return p, z, a, dest


def fit(s):
    t.manual_seed(s)
    x, j, h, dom = source("fit", "trainB")
    ix = t.cat([t.randperm(4200)[:900], 4200 + t.randperm(1800)[:900]])
    x, j, h, dom = [v[ix] for v in (x, j, h, dom)]
    for inv in [False, True]:
        t.manual_seed(s)
        net = Intent(s)
        opt = t.optim.AdamW(
            [
                {"params": net.net.parameters(), "lr": 0.00025},
                {
                    "params": list(net.proj.parameters())
                    + list(net.act.parameters())
                    + list(net.goal.parameters()),
                    "lr": 0.008,
                },
            ]
        )
        for epoch in range(4):
            k = (j + 3 * epoch) % 10
            v = randomize(x, s + epoch) if epoch % 2 else x
            y = observed(v, k, 0)[0]
            truth = at(v, k)
            lab = labels(v, k)
            ctx = memory16(h, k) * (t.rand(len(x), 1, 1) > 0.45)
            for b in t.randperm(len(x)).split(100):
                p, z, a, g = net(design(y[b], k[b]), ctx[b])
                err = (p - truth[b]).norm(dim=-1)
                task = (
                    err.square().mean(1) / 16
                    + 0.1 * err.amax(1)
                    + 0.15 * (g - truth[b, -1]).square().mean(1) / 16
                )
                risk = t.stack([task[dom[b] == i].mean() for i in (0, 1)])
                off = k[b] < 5
                loss = risk.mean() + F.cross_entropy(a[off], lab[b][off])
                if inv:
                    # intervention on camera noise, no basketball-state change
                    q, w, _, _ = net(
                        design(y[b] + 0.3 * t.randn_like(y[b]), k[b]), ctx[b]
                    )
                    loss = (
                        loss
                        + 0.3 * (q - p).square().mean()
                        + 0.4 * (w - z).square().mean()
                        + 0.25 * risk.max()
                        + 0.5
                        * (z[dom[b] == 0].mean(0) - z[dom[b] == 1].mean(0))
                        .square()
                        .mean()
                    )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        t.save(net.state_dict(), V / f"{s}-{inv}.pt")
        print(s, inv, float(loss.detach()), flush=True)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
