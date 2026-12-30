import numpy as np, torch, csv
from torch import nn
from torch.nn import functional as F
from pathlib import Path

torch.set_num_threads(2)
torch.manual_seed(19)


def fit(items):
    data = []
    classes = {}
    for a in items:
        v = np.load(a)
        data.extend(
            zip(
                v["app"],
                [
                    classes.setdefault((str(a), int(n)), len(classes)) if n >= 0 else -1
                    for i, n in v["ix"]
                ],
            )
        )
    X = torch.tensor(np.stack([x for x, y in data]), dtype=torch.float) / 255
    Y = torch.tensor([y for x, y in data])
    m = nn.Sequential(
        nn.Linear(128, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 32)
    )
    d = nn.Linear(32, 1)
    idnet = nn.Linear(32, len(classes))
    opt = torch.optim.AdamW(
        [*m.parameters(), *d.parameters(), *idnet.parameters()], lr=0.004
    )
    for epoch in range(24):
        for k in torch.randperm(len(X)).split(192):
            h = m(X[k] + 0.01 * torch.randn_like(X[k]))
            loss = F.binary_cross_entropy_with_logits(
                d(h).flatten(), (Y[k] >= 0).float()
            ) + 0.5 * F.cross_entropy(idnet(h), Y[k], ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m, d


def main():
    files = sorted(Path("sports").glob("*.npz"))
    with open("results/crops.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["validation", "examples", "tp", "fp", "fn", "tn"])
        for a in files:
            m, d = fit([b for b in files if b != a])
            v = np.load(a)
            p = d(m(torch.Tensor(v["app"]) / 255)).flatten().detach().numpy() > 0
            y = v["ix"][:, 1] >= 0
            w.writerow(
                [a.name, len(p), sum(y & p), sum(~y & p), sum(y & ~p), sum(~y & ~p)]
            )
    m, d = fit(files)
    torch.save(
        dict(encoder=m.state_dict(), proposal=d.state_dict()), "weights/crops.pt"
    )
    Path("embedding").mkdir(exist_ok=True)
    with torch.no_grad():
        for p in sorted(Path("features").glob("*.npz")):
            z = m(torch.Tensor(np.load(p)["app"]) / 255)
            np.savez_compressed(
                "embedding/" + p.name,
                x=F.normalize(z).numpy().astype("f2"),
                q=d(z).sigmoid().flatten().numpy().astype("f2"),
            )


if __name__ == "__main__":
    main()
