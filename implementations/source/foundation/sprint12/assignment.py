from common import *


def velocity(y):
    return t.diff(y, dim=1, prepend=y[:, :1]) * 5


class Assign(nn.Module):
    def __init__(self):
        super().__init__()
        self.cost = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 1))
        self.unmatched = nn.Parameter(t.tensor(-2.0))

    def forward(self, y, m):
        a = y[:, :, :5]
        d = y[:, :, 5:10]
        ball = y[:, :, 10:]
        dist = t.cdist(d, a)
        dv = velocity(d)
        av = velocity(a)
        near = (
            t.cdist(a, a)
            .masked_fill(
                t.eye(5, dtype=t.bool) | m[:, :, :5, None] | m[:, :, None, :5], 100
            )
            .amin(-1)
        )
        f = t.stack(
            [
                dist / 6,
                t.cdist(d, a + 0.4 * av) / 6,
                t.cdist(dv, av) / 12,
                t.cdist(d, ball).expand_as(dist) / 12,
                t.cdist(ball, a).expand_as(dist) / 12,
                (near < 6).float()[:, :, None].expand_as(dist),
                t.cdist(d - 0.2 * dv, a) / 6,
            ],
            -1,
        )
        z = self.cost(f).squeeze(-1) - dist / 3
        z = z.masked_fill(m[:, :, None, :5], -50)
        logits = t.cat([z, self.unmatched.expand_as(z[..., :1])], -1)
        lag = logits.softmax(-1)
        return logits + 1.4 * t.cat([lag[:, :1], lag[:, :-1]], 1)


def labels(i):
    return t.tensor(np.load(W / f"d{i}.npz")["marks"]).long()


def fit():
    x, _ = read(0)
    truth = labels(0)
    m = t.zeros(x.shape[:-1], dtype=t.bool)
    for seed in seeds:
        t.manual_seed(seed)
        net = Assign()
        opt = t.optim.AdamW(net.parameters(), lr=0.02)
        for h in t.randperm(len(x)).split(96):
            q = net(x[h], m[h])
            loss = F.cross_entropy(q.flatten(0, 2), truth[h].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        t.save(net.state_dict(), W / f"assign{seed}.pt")


def getnet(seed):
    net = Assign()
    net.load_state_dict(t.load(W / f"assign{seed}.pt"))
    return net.eval()


@t.no_grad()
def audit():
    x, _ = read(2)
    truth = labels(2)
    out = []
    for seed in seeds:
        net = getnet(seed)
        pred = t.cat(
            [
                net(q, t.zeros(q.shape[:-1], dtype=t.bool)).argmax(-1)
                for q in x.split(100)
            ]
        )

        def events(a):
            return (a[:, 1:] != a[:, :-1]) & (a[:, 1:] < 5) & (a[:, :-1] < 5)

        hit = 0
        lags = []
        for i, k, j in events(truth).nonzero().tolist():
            choices = [
                v
                for v in range(max(0, k - 5), min(39, k + 6))
                if pred[i, v, j] == truth[i, k, j]
                and pred[i, v + 1, j] == truth[i, k + 1, j]
            ]
            if choices:
                lags.append(min(abs(v - k) for v in choices))
        out.append(
            dict(
                seed=seed,
                accuracy=(pred == truth).float().mean().item(),
                unmatched=(pred[truth == 5] == 5).float().mean().item(),
                pred_switch=int(events(pred).sum()),
                true_switch=int(events(truth).sum()),
                found=len(lags),
                median_s=float(np.median(lags) * 0.2),
            )
        )
    dump("assignment", out)
    print(out)


if __name__ == "__main__":
    fit()
    audit()
