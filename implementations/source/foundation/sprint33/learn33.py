"""Fit on S only. All candidate features are derived from pixels."""

from paths33 import *


def summarize(v):
    return [v.mean(1), v.max(1), v[:, 0], v[:, -1], (v > 3).mean(1)]


def features(z):
    bank = z["bank"]
    linear, cubic, relative = z["modes"]
    mass = z["mass"]
    quick = bank[1]
    agree = mass.reshape(len(quick), 201, 10)
    valid = agree > 0
    base = [
        valid.mean(1),
        agree.mean(1),
        agree[:, :20].mean(1),
        agree[:, -20:].mean(1),
        z["confidence"].mean(1),
        z["edge"].mean(1),
        z["near"].max(1),
    ]
    out = []
    for j, y in enumerate(bank):
        vel = norm(np.diff(y, axis=1))
        turn = norm(np.diff(y, n=2, axis=1))
        proximity = norm(y[:, :, :, None] - quick[:, :, None, :, :])
        mate = slots[:, None] // 5 == slots[None, :] // 5
        nearest = np.where(mate, 80, proximity).min(-1)
        collide = (
            np.where(mate & (slots[:, None] != slots), proximity, 80).min(-1) < 1
        ).mean(1)
        a = [*base, *summarize(vel), *summarize(turn), *summarize(nearest), collide]
        for b in [quick, cubic, relative, linear, bank[4]]:
            a += summarize(norm(y - b))
        a.extend([np.full_like(collide, j == k) for k in range(7)])
        out.append(np.stack(a, -1))
    return np.stack(out, axis=2).astype("f")


def network(x, w):
    mu, sd, a, b, c, d = w
    h = np.maximum(0, ((x - mu) / sd).clip(-6, 6) @ a + b)
    return h @ c + d


def prob(x, w):
    return 1 / (1 + np.exp(-network(x, w)[..., 0].clip(-20, 20)))


def fit(x, y, epochs, seed):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mu = x.mean(0)
    sd = x.std(0).clip(0.0001)
    xx = torch.from_numpy(((x - mu) / sd).clip(-6, 6).astype("f"))
    yy = torch.from_numpy(y.astype("f"))
    net = nn.Sequential(nn.Linear(xx.shape[1], 48), nn.ReLU(), nn.Linear(48, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(xx)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(xx[idx])[:, 0], yy[idx]
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    return [mu, sd, *[p.detach().numpy().T.copy() for p in net.parameters()]]


def pick(bank, choice):
    return np.take_along_axis(bank, choice[None, :, None, :, None], 0)[0]


def select(z, x, w, margin):
    pred = prob(x, w)
    top = pred.argmax(2)
    local = pred[:, :, 1]
    change = pred.max(2) - local > margin
    selected = np.where(change, top, 1)
    return pick(z["bank"], top), pick(z["bank"], selected), pred, selected


def fit_rank():
    x = []
    y = []
    truth = np.load(S / "S.npy", mmap_mode="r")
    for i in range(0, 1200, 30):
        z = dict(np.load(R / f"dev{i}.npz"))
        x.append(features(z))
        d = norm(z["bank"] - truth[i : i + 30, grid + 50, :10])
        y.append(d.max(2).transpose(1, 2, 0))
    x = np.concatenate(x)
    y = np.concatenate(y)
    w = fit(x[:900].reshape(-1, x.shape[-1]), (y[:900] <= 5).ravel(), 14, 333)
    p = prob(x, w)
    best = p.argmax(-1)
    selected = []
    for margin in [0, 0.005, 0.015, 0.03, 0.06, 0.12, 0.2]:
        g = np.where(p.max(-1) > p[:, :, 1] + margin, best, 1)
        e = np.take_along_axis(y, g[..., None], 2)[..., 0][900:1050]
        selected.append([margin, float((e <= 5).mean()), float(e.mean())])
    margin = max(selected, key=lambda a: (a[1], -a[2], a[0]))[0]
    write(
        "tune",
        dict(
            margins=selected,
            choice=margin,
            brier=((p[1050:] - (y[1050:] <= 5)) ** 2).mean(),
        ),
    )
    np.savez("evidence/rank", *w)
    print(selected, margin, flush=True)


if __name__ == "__main__":
    fit_rank()
