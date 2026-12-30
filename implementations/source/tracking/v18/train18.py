import os, gzip, json, csv, math, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F

D = Path(os.environ["D"])
torch.manual_seed(18)
torch.set_num_threads(3)
rng = np.random.default_rng(18)


def samples(path):
    rows = json.load(gzip.open(path))
    for j in range(2, len(rows) - 9, 5):
        r = rows[j]
        ns = sorted(r[3], key=lambda n: r[3][n][2])
        if len(ns) != 10 or any(
            s[0] != r[0]
            or abs(s[1] - r[1] + (i - 2) * 200) > 130
            or s[3].keys() != r[3].keys()
            for i, s in enumerate(rows[j - 2 : j + 10])
        ):
            continue
        yield [[s[3][n][:2] for n in ns] for s in rows[j - 2 : j + 10]]


def features(x, h, a):
    # Two preceding and following positions, relative geometry of teammates/opponents
    s = torch.arange(len(x))
    L = x[:, 2]
    R = x[s, h + 2]
    v = L - x[:, 1]
    w = x[s, h + 3] - R
    base = L + (R - L) * (a / h)[:, None, None]
    v1 = (R - L) / h[:, None, None]
    q = lambda v: v[:, None, None].expand(-1, 10, 1)
    f = torch.cat([v, w, v1, base / 50, q(a / h), q(h / 8)], -1)
    return f, base


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.start = nn.Linear(10, 24)
        if mode == "transformer":
            self.att = nn.TransformerEncoderLayer(
                24, 3, 48, dropout=0, batch_first=True
            )
        self.out = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, f):
        y = self.start(f).relu()
        if self.mode == "graph":
            d = torch.cdist(f[:, :, 6:8] * 50, f[:, :, 6:8] * 50)
            y = y + torch.bmm(torch.softmax(-d / 9 - torch.eye(10) * 100, -1), y)
        elif self.mode == "transformer":
            y = self.att(y)
        return self.out(y)


def batch(x):
    h = torch.randint(2, 9, (len(x),))
    a = (torch.rand(len(x)) * (h - 1)).long() + 1
    f, b = features(x + torch.randn_like(x) * 0.55, h, a)
    return f, x[torch.arange(len(x)), 2 + a] - b, h


def main():
    start = time.time()
    files = sorted(D.glob("*.traj.gz"))
    assert len(files) == 8 and not {p.name[:10] for p in files} & {
        r["game"] for r in json.load(open("inputs/manifest.json"))
    }
    sets = []
    for p in files:
        x = torch.tensor(np.array(list(samples(p)), dtype="f"))
        print(p.name, len(x), flush=True)
        sets.append(x)
    x = torch.cat(sets[:6])
    valid = batch(sets[6])
    test = batch(sets[7])
    scores = []
    for mode in ("mlp", "graph", "transformer"):
        net = Net(mode)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        best = 1e8
        for epoch in range(10):
            for ix in torch.randperm(len(x)).split(256):
                f, y, h = batch(x[ix])
                p = net(f)
                var = p[:, :, 2].clamp(-3, 5)
                loss = (
                    ((p[:, :, :2] - y) ** 2).sum(-1) * 0.5 * torch.exp(-var) + var
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                mae = (net(valid[0])[:, :, :2] - valid[1]).norm(dim=-1).mean().item()
                if mae < best:
                    torch.save(net.state_dict(), f"weights/{mode}.pt")
                    best = mae
        net.load_state_dict(torch.load(f"weights/{mode}.pt", weights_only=True))
        net.eval()
        with torch.no_grad():
            f, y, h = test
            p = net(f)
            e = (p[:, :, :2] - y).norm(dim=-1)
            for k in [0, *range(2, 9)]:
                ix = h > 0 if not k else h == k
                scores.append(
                    [
                        mode,
                        best,
                        k,
                        int(ix.sum()) * 10,
                        y[ix].norm(dim=-1).mean().item(),
                        e[ix].mean().item(),
                        (e[ix] <= 5).float().mean().item(),
                    ]
                )
            print(scores[-8], time.time() - start, flush=True)
            if mode == "mlp":
                np.savez(
                    "weights/mlp.npz",
                    **{k: v.numpy() for k, v in net.state_dict().items()},
                )
    with open("results/training.csv", "w") as out:
        csv.writer(out).writerows(
            [
                [
                    "net",
                    "validation_mae",
                    "steps",
                    "samples",
                    "linear_mae",
                    "model_mae",
                    "within5",
                ],
                *scores,
            ]
        )


if __name__ == "__main__":
    main()
