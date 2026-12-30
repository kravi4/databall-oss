from jersey import *
import warnings, time

sys.path.insert(0, "../sprint31")
from bundle import bundle
from common import geo, old, diagnostic, pair, write, inverse
from paths import joint, norm


def features(f, p):
    vals = [p, f["h"], f["d"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for a in [f["raw"], f["learn"]]:
            for z in [a[:, :53, 1], a[:, 53:106, 1], a[:, 106:143, 0], a[:, 143:, 0]]:
                for part in np.array_split(z, 3, 1):
                    vals.append(
                        np.stack([np.nanmedian(part, 1), np.isfinite(part).mean(1)], 1)
                    )
        for part in np.split(f["key"][:, :45], 3, 1):
            vals.append(np.stack([np.nanmedian(part, 1), np.isfinite(part).mean(1)], 1))
        vals.append(f["key"][:, 82:].reshape(len(p), 1, -1).mean(2))
    return np.nan_to_num(np.concatenate(vals, 1)).astype("f")


def target(h):
    B = (
        np.array([[1 / 23.5, 0, -70.5 / 23.5], [0, 0.04, -1], [0, 0, 1]])
        @ np.linalg.inv(h[:, :9].reshape(-1, 3, 3))
        @ np.array([[240, 0, 240], [0, 240, 144], [0, 0, 1]])
    )
    return np.c_[(B / B[:, 2:, 2:]).reshape(-1, 9)[:, :8], h[:, 9]]


def fit():
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(432)
    xx = []
    yy = []
    for i in range(300, 1200, 30):
        p = np.load(R31 / f"out{i}.npz")["camCD"]
        for j in range(i, i + 30):
            f = dict(np.load(R31 / f"lines{j}.npz"), key=np.load(R31 / f"key{j}.npy"))
            x = features(f, p[j - i])
            xx.append(x)
            yy.append(target(np.load(R31 / f"t{j}.npz")["h"]))
    x = np.vstack(xx)
    y = np.vstack(yy).astype("f")
    n = 840 * 201
    mu = x[:n].mean(0)
    sd = x[:n].std(0).clip(0.001)
    ym = y[:n].mean(0)
    ys = y[:n].std(0).clip(0.01)
    X = torch.tensor(((x - mu) / sd).clip(-5, 5))
    Y = torch.tensor((y - ym) / ys)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 96),
        nn.ReLU(),
        nn.Linear(96, 64),
        nn.ReLU(),
        nn.Linear(64, 9),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(24):
        for ix in torch.randperm(n).split(1024):
            loss = nn.functional.smooth_l1_loss(net(X[ix]), Y[ix], beta=0.3)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        err = net(X[n:]).numpy() * ys + ym - y[n:]
        print(
            "validation MAE",
            np.mean(abs(err), 0),
            "before",
            np.mean(abs(x[n:, :9] - y[n:]), 0),
        )
        np.savez(
            "evidence/restart",
            mu,
            sd,
            ym,
            ys,
            *[a.detach().numpy() for a in net.parameters()],
        )


def camera_set(f, w):
    p, diag = bundle(f, True)
    x = features(f, p)
    z = ((x - w[0]) / w[1]).clip(-5, 5)
    for j in [4, 6, 8]:
        z = z @ w[j].T + w[j + 1]
        if j < 8:
            z = np.maximum(z, 0)
    b = z * w[3] + w[2]
    # Trigger learned fallback on weak anchors or disagreement across independent probes.
    probes = np.array(
        [[-0.7, 0.3], [0.7, 0.3], [0, -0.3], [0.7, -0.3], [-0.7, -0.3]]
    ) * 240 + [240, 144]

    def test(h):
        return geo.project(h[None], np.broadcast_to(probes, (1, 201, 5, 2)))[0]

    disagreement = norm(test(b) - test(p)).max(1)
    weak = (p[:, 9] < 119) | (f["key"][:, 82:].sum(1) < 18)
    blend = np.where(weak, 0.85, np.clip((disagreement - 0.6) / 2, 0.06, 0.92))
    v = p[:, :9] + blend[:, None] * (b - p[:, :9])
    change = abs(np.diff(v, axis=0))
    shot = np.cumsum(
        np.r_[0, (change[:, 1] > 0.085) | (change[:, 5] > 0.11) | (change[:, 2] > 0.10)]
    )
    out = np.zeros_like(v)
    den = np.zeros(201)
    for offset in range(-3, 4):
        j = (np.arange(201) + offset).clip(0, 200)
        wt = (shot == shot[j]) * (4 - abs(offset)) * (0.2 + 0.8 * (p[j, 9] > 60))
        out += v[j] * wt[:, None]
        den += wt
    return (
        p,
        np.c_[out / den[:, None], p[:, 9]],
        np.r_[diag, (blend > 0.5).sum(), shot[-1]],
    )


if __name__ == "__main__":
    fit()
