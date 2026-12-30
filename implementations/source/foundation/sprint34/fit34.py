"""Development-only training. No U evaluation inputs."""

from recover33 import *
from camera import features as geometry_features, target
from privileged import assignment

T = Path(os.environ["D33"])


def fit(x, y, name, epochs):
    import torch
    import torch.nn as nn

    torch.manual_seed(347)
    torch.set_num_threads(1)
    x = x.astype("f")
    mu = x.mean(0)
    sd = x.std(0).clip(0.0001)
    xx = torch.from_numpy(((x - mu) / sd).clip(-5, 5))
    yy = torch.from_numpy(y.astype("f"))
    camera = name == "lens"
    if camera:
        center = y.mean(0).astype("f")
        scale = y.std(0).clip(0.005).astype("f")
        yy = (yy - torch.tensor(center)) / torch.tensor(scale)
    else:
        center = np.zeros(8, "f")
        scale = np.ones(8, "f")
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 96),
        nn.ReLU(),
        nn.Linear(96, 64),
        nn.ReLU(),
        nn.Linear(64, len(center)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(epochs):
        if epoch == epochs - 4:
            opt.param_groups[0]["lr"] = 0.0007
        for ix in torch.randperm(len(xx)).split(2048):
            z = net(xx[ix])
            a = yy[ix]
            if camera:
                loss = nn.functional.smooth_l1_loss(z, a, beta=0.15)
            else:
                ok = a[:, 0] < 5
                loss = nn.functional.cross_entropy(
                    z[:, :6], a[:, 0].long()
                ) + 0.4 * nn.functional.smooth_l1_loss(z[ok, 6:], a[ok, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 4 == 0:
            print(name, epoch, len(x), float(loss.detach()), flush=True)
    np.savez(
        "evidence/" + name,
        mu,
        sd,
        center,
        scale,
        *[p.detach().numpy() for p in net.parameters()],
    )


if __name__ == "__main__":
    X = []
    Y = []
    U = []
    V = []
    for i in range(0, 900, 30):
        z = np.load(T / f"out{i}.npz")
        raw = []
        patch = []
        gt = []
        for j in range(i, i + 30):
            f = dict(np.load(T / f"geo{j}.npz"))
            m = np.load(T / f"t{j}.npz")
            p = np.load(T / f"p{j}.npz")
            valid = np.isfinite(f["raw"]).any(2).sum(1) > 15
            X.append(geometry_features(f, z["camF"][j - i])[valid])
            Y.append(target(m["h"])[valid])
            raw.append(p["a"][::9])
            patch.append(p["crops"][::9])
            gt.append(m["uv"][::9])
        raw = np.stack(raw)
        gt = np.stack(gt)
        win = assignment(raw, gt)
        valid = np.isfinite(raw[..., 0])
        U.append(np.stack(patch)[valid].reshape(-1, 400))
        dx = np.take_along_axis(gt, win.clip(0)[..., None], 2) - raw[..., 1:3]
        V.append(
            np.concatenate([np.where(win < 0, 5, win % 5)[..., None], dx], -1)[valid]
        )
    fit(np.vstack(X), np.vstack(Y), "lens", 27)
    fit(np.vstack(U), np.vstack(V), "reader", 13)
