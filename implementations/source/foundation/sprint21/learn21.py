import sys

sys.path.insert(0, "../sprint20")
from route20 import *

N = Path(os.environ["N"])


def data():
    with np.load(M / "H.npz") as z:
        return [t.tensor(z[k]) for k in ["x", "j", "a", "edge", "ids", "call"]]


class Hierarchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph = Memory()
        self.team = nn.GRU(8, 20, batch_first=True)
        self.head = nn.Linear(20, 6)
        self.help = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x, lag):
        p, a = self.graph(x, lag)
        summary = t.cat(
            [a, p.amax(3).mean(2, True), p[:, :, :, :5].sum(2).amax(2, True)], 2
        )
        c = a + self.head(self.team(summary)[0])
        local = t.stack([p[..., 5], p.amax(3), x[..., 2].mean(3), x[..., 0].mean(3)], 3)
        null = self.help(t.cat([local, c[:, :, None, :].expand(-1, -1, 5, -1)], 3))
        return p, c, null


def fit(s):
    t.manual_seed(s)
    x, j, a, e, *_ = data()
    feat = inputs(observed(x, j, 0)[0], j)
    model = Hierarchy()
    model.graph.load_state_dict(fetch(s).state_dict())
    opt = t.optim.AdamW(model.parameters(), lr=0.008)
    wt = 1 / t.bincount(a[:800].flatten()).float()
    for epoch in range(6):
        for b in t.randperm(800).split(50):
            p, c, v = model(feat[b], [0, 5, 39][epoch % 3])
            loss = (
                F.nll_loss(p.flatten(0, 2).clamp_min(1e-8).log(), e[b].flatten())
                + F.cross_entropy(c.transpose(1, 2), a[b], wt)
                + F.binary_cross_entropy_with_logits(
                    v.squeeze(3), (e[b] == 5).float(), pos_weight=t.tensor(25.0)
                )
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch, float(loss.detach()), flush=True)
    with t.no_grad():
        v = model(feat[800:950], 39)[2].flatten()
    b = t.tensor([1.0, -3.0], requires_grad=True)
    opt = t.optim.Adam([b], lr=0.05)
    for i in range(120):
        loss = F.binary_cross_entropy_with_logits(
            v * b[0] + b[1], (e[800:950] == 5).float().flatten()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    t.save((model.state_dict(), b.detach()), N / f"net{s}.pt")


@lru_cache(None)
def get(s):
    m = Hierarchy()
    w, b = t.load(N / f"net{s}.pt")
    m.load_state_dict(w)
    return m.eval(), b


@t.no_grad()
def state(y, j, lag=39):
    f = inputs(y, j)
    rows = []
    for s in seeds:
        m, b = get(s)
        p, c, z = m(f, lag)
        u = (b[0] * z + b[1]).sigmoid()
        rows.append((p, c, u))
    p, c, u = [t.stack(v).mean(0) for v in zip(*rows)]
    q = t.cat([p[..., :5] / p[..., :5].sum(3, True).clamp_min(1e-7) * (1 - u), u], 3)
    return q, c


if __name__ == "__main__":
    fit(int(sys.argv[1]))
