import sys

sys.path.insert(0, "../sprint17")
from forecast17 import *

K = Path(os.environ["K"])
t.set_num_threads(1)


def fixture(n, s):
    t.manual_seed(s)
    r = t.arange(n)
    j = t.randint(10, (n,))
    pos = t.rand(n, 5, 2) * t.tensor([33, 41]) + t.tensor([54, 4])
    vel = t.randn_like(pos)
    d = pos + t.tensor([3.0, 0])
    tau = t.randint(3, 12, (n, 1)) + t.tensor([0, 16])
    lag = t.randint(1, 8, (n, 2))
    act = t.randint(1, 6, (n, 2))
    xs = []
    cs = []
    ls = []
    es = []
    for i in range(40):
        vel = vel * 0.91 + t.randn_like(vel) * 0.53
        pos = (pos + vel.clamp(-2, 2)).clamp_min(1).minimum(t.tensor([93, 49]))
        ball = pos[:, i // 12]
        b = (i >= tau + lag).sum(1)
        c = t.where(b > 0, act[r, b - 1], 0)
        idx = t.arange(5).repeat(n, 1)
        idx[c == 2, :2] = t.tensor([1, 0])
        idx[c == 3, 1] = 0
        idx[c == 4] = (t.arange(5) + t.randint(1, 5, (int((c == 4).sum()), 1))) % 5
        goal = pos[r[:, None], idx] + t.tensor([3.0, 0])
        goal[c == 1, 2] = ball[c == 1]
        goal[c == 5, 3, 0] -= 3
        d = d + ((goal - d) * 0.56).clamp(-2.4, 2.4) + t.randn_like(d) * 0.22
        xs.append(t.cat([pos, d, ball[:, None]], 1))
        cs.append(c)
        ls.append(t.where(b > 0, lag[r, b - 1], 0))
        es.append(idx)
    x = t.stack(xs, 1)
    flip = t.rand(n) < 0.5
    x[flip, :, :, 0] = 94 - x[flip, :, :, 0]
    return x, j, t.stack(cs, 1), t.stack(ls, 1), t.stack(es, 1)


def features(y, j):
    off = (j < 5)[:, None, None, None]
    opp = t.where(off, y[:, :, 5:10], y[:, :, :5])
    same = t.where(off, y[:, :, :5], y[:, :, 5:10])
    dist = (
        t.cdist(opp, same)
        .masked_fill((j % 5)[:, None, None, None] == t.arange(5), 90)
        .min(-1)
        .values
    )
    v = opp.diff(dim=1, prepend=opp[:, :1])
    slot = (j % 5)[:, None, None] == t.arange(5)
    sign = t.where(opp[..., 0].mean(2) > 47.0, 1.0, -1.0)[:, :, None, None] * t.where(
        off, -1.0, 1.0
    )
    anchor = opp + t.cat([sign * 3, sign * 0], 3)
    f = t.cat(
        [
            (opp - t.tensor([47, 25])) / 30,
            v / 2,
            (opp - y[:, :, 10:]) / 16,
            dist[..., None] / 8,
            slot[..., None].expand_as(sign.expand(-1, -1, 5, -1)).float(),
            sign.expand(-1, -1, 5, -1),
            off.expand(-1, 40, 5, 1).float(),
        ],
        3,
    )
    return f, anchor


class React(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(10, 24, batch_first=True)
        self.head = nn.Linear(24, 4)
        self.event = nn.Linear(48, 8)

    def forward(self, f, q):
        n = len(f)
        z = (
            self.gru(f.transpose(1, 2).reshape(n * 5, 40, 10))[0]
            .reshape(n, 5, 40, 24)
            .transpose(1, 2)
        )
        a = self.head(z)
        w = (a[..., 0] + 3 * f[..., 7]).softmax(2)
        pred = ((q + a[..., 1:3] * 2) * w[..., None]).sum(2)
        evt = self.event(t.cat([z.mean(2), (z * w[..., None]).sum(2)], 2))
        return pred, evt, w, a[..., 3]


def train(s):
    x, j, c, l, idx = fixture(1800, 7200 + s)
    f, q = features(observed(x, j, 0)[0], j)
    truth = at(x, j)
    label = idx.gather(2, (j % 5)[:, None, None].expand(-1, 40, 1)).squeeze(2)
    weight = 1 / t.bincount(c.flatten()).float()
    weight /= weight.mean()
    for arm in ["refit", "robust", "tail", "mine", "adaptive"]:
        t.manual_seed(s)
        net = React()
        opt = t.optim.AdamW(net.parameters(), lr=0.009)
        difficulty = t.ones(len(j))
        for epoch in range(6):
            ids = t.randperm(len(j))
            if epoch and arm == "mine":
                ids = t.cat([ids, difficulty.topk(360).indices])
            for b in ids.split(120):
                p, e, w, logit = net(f[b], q[b])
                sq = (p - truth[b]).square().sum(-1)
                err = (sq + 1e-5).sqrt()
                u = sq.mean(1)
                difficulty[b] = u.detach()
                loss = u.mean()
                if arm == "robust":
                    loss = (1 + sq).sqrt().mean() * 4
                if arm in ["tail", "mine", "adaptive"]:
                    a = (
                        (difficulty[b] / difficulty.mean().clamp_min(1)).clamp(0.5, 2)
                        if arm == "adaptive"
                        else 1
                    )
                    loss = (
                        (a * u).mean()
                        + 0.12 * u.topk(max(1, len(b) // 10)).values.mean()
                        + 0.4 * err.logsumexp(1).mean()
                        + 0.2
                        * (p.diff(dim=1).norm(dim=-1) - 3.6).relu().square().mean()
                    )
                defmask = j[b] >= 5
                loss += (
                    F.cross_entropy(e[:, :, :6].transpose(1, 2), c[b], weight=weight)
                    + 0.04 * (e[:, :, 6] - l[b]).square().mean()
                    + F.cross_entropy(logit[defmask].transpose(1, 2), label[b][defmask])
                    + 2
                    * F.binary_cross_entropy_with_logits(
                        e[:, :-2, 7], (err[:, 2:] > 5).float()
                    )
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(arm, epoch, float(difficulty.mean()), flush=True)
        t.save(net.state_dict(), K / f"{arm}{s}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
