import sys

sys.path.insert(0, "../sprint19")
from model19 import *

M = Path(os.environ["M"])


def inputs(y, j):
    d = y[:, :, 5:10]
    o = y[:, :, :5]
    diff = d[:, :, :, None] - o[:, :, None]
    dd = dist(diff)
    mv = dist(diff.diff(dim=1, prepend=diff[:, :1]))
    missing = t.arange(10) == j[:, None]
    flag = missing[:, None, 5:, None] | missing[:, None, None, :5]
    db = dist(d - y[:, :, 10:])
    ob = dist(o - y[:, :, 10:])
    time = t.arange(40)
    feat = t.stack(
        [
            dd / 10,
            mv / 3,
            db[..., None].expand_as(dd) / 20,
            ob[:, :, None].expand_as(dd) / 20,
            flag.expand_as(dd).float(),
        ],
        -1,
    )
    feat[..., :4] = feat[..., :4].masked_fill(flag[..., None], 0.0)
    return feat


def bound(p):
    return t.cat(
        [p[..., :5] / (p[..., :5].sum(2, True) / 1.35).clamp_min(1), p[..., 5:]], 3
    )


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(5, 12, batch_first=True)
        self.state = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 6))
        self.score = nn.Linear(12, 1)
        self.null = nn.Linear(12, 1)

    def forward(self, x, lag, memory=True):
        n = len(x)
        seq = x.permute(0, 2, 3, 1, 4).reshape(-1, 40, 5)
        z = (
            self.gru(seq if memory else seq.reshape(-1, 1, 5))[0]
            .reshape(n, 5, 5, 40, 12)
            .permute(0, 3, 1, 2, 4)
        )
        if memory:
            r = t.arange(40)
            a = z.mean((2, 3))
            w = (
                (a @ a.transpose(1, 2) / 3 - (r[:, None] - r).abs() / 5)
                .masked_fill(r > r[:, None] + lag, -t.inf)
                .softmax(2)
            )
            z = 0.6 * z + 0.4 * (w @ z.flatten(2)).view_as(z)
        feat = t.cat([z.mean((2, 3)), z.amax((2, 3))], 2)
        logit = self.score(z).squeeze(-1) - 2 * x[..., 0] - 1.7 * x[..., 4]
        logits = t.cat([logit, self.null(z.mean(3)) - 3], 3)
        p = logits.softmax(3)
        for _ in range(4):
            p = bound(p)
            p = p / p.sum(3, True)
        return p, self.state(feat)


def exposed():
    with np.load(L / "G.npz") as z:
        x, j, a, e = [t.tensor(z[k]) for k in ("x", "j", "call", "edge")]
    a[a == 5] = 4
    for b in range(1, 5):
        mask = (a[:, b:] == 0) & (a[:, :-b] > 0) & (a[:, :-b] < 5)
        a[:, b:][mask] = 5
    return x, j, a, e


def train(seed):
    t.manual_seed(seed)
    x, j, a, e = exposed()
    f = inputs(observed(x[:900], j[:900], 0)[0], j[:900])
    net = Memory()
    opt = t.optim.AdamW(net.parameters(), lr=0.012)
    weight = 1 / t.bincount(a[:900].flatten()).float()
    for ep in range(6):
        for ix in t.randperm(900).split(50):
            p, c = net(f[ix], [0, 5, 39][ep % 3])
            loss = F.nll_loss(
                p.clamp_min(1e-10).log().flatten(0, 2), e[ix].flatten()
            ) + F.cross_entropy(c.transpose(1, 2), a[ix], weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(ep, float(loss.detach()), flush=True)
    t.save(net.state_dict(), M / f"memory{seed}.pt")


@lru_cache(None)
def fetch(s):
    net = Memory()
    net.load_state_dict(t.load(M / f"memory{s}.pt"))
    return net.eval()


@t.no_grad()
def classify(y, j, lag=39, memory=True):
    f = inputs(y, j)
    return [t.stack(v).mean(0) for v in zip(*[fetch(s)(f, lag, memory) for s in seeds])]


if __name__ == "__main__":
    train(int(sys.argv[1]))
