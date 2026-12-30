from sim26 import D, grid
import torch as t, numpy as np, os, json
from torch import nn

t.set_num_threads(3)
norm = lambda x: np.linalg.norm(x, axis=-1)


def fill(obs, times, query, lag=500):
    # indexing within selected clocks only
    n, m, k, _ = obs.shape
    ok = np.isfinite(obs[..., 0])
    i = np.arange(m)[None, :, None]
    prev = np.maximum.accumulate(np.where(ok, i, 0), 1)
    nxt = np.minimum.accumulate(np.where(ok, i, m)[:, ::-1], 1)[:, ::-1]

    def gather(v, j):
        return np.take_along_axis(v, j[..., None], 1)

    q = query[None, :, None]
    l = prev[:, np.searchsorted(times, query, side="right") - 1]
    h = nxt[:, np.searchsorted(times, query)]
    h = np.where((h == m) | (times[h.clip(max=m - 1)] > q + lag), l, h)
    left = gather(obs, l)
    right = gather(obs, h)
    dt = q - times[l]
    future = times[h] - q
    w = dt / (dt + future).clip(1)
    z = left + w[..., None] * (right - left)
    return z.astype("f"), np.stack([dt / 50, future.clip(0) / 50], -1).astype("f")


def features(z, g):
    x = z[:, :, :10]
    v = np.diff(x, axis=1, prepend=x[:, :1])
    opp = np.roll(x, 5, axis=2).reshape(len(x), 40, 2, 5, 2)
    rel = opp[:, :, :, None] - x.reshape(len(x), 40, 2, 5, 1, 2)
    ix = norm(rel).argmin(-1)
    near = np.take_along_axis(rel, ix[..., None, None], 4).squeeze(4).reshape(x.shape)
    return np.concatenate(
        [
            (x - [75, 25]) / 20,
            v / 3,
            g[:, :, :10],
            (z[:, :, 10:] - x) / 20,
            near / 8,
            np.broadcast_to(
                np.arange(10)[None, None, :, None] >= 5, x.shape[:-1] + (1,)
            ),
        ],
        -1,
    ).astype("f")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(11, 24)
        self.graph = nn.MultiheadAttention(24, 3, batch_first=True)
        self.temp = nn.Sequential(
            nn.Conv1d(24, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 24, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 5, 1),
        )

    def forward(self, x):
        b = len(x)
        q = self.enc(x).reshape(-1, 10, 24)
        q = q + self.graph(q, q, q, need_weights=False)[0]
        y = (
            self.temp(
                q.reshape(b, 40, 10, 24)
                .transpose(1, 2)
                .reshape(-1, 40, 24)
                .transpose(1, 2)
            )
            .transpose(1, 2)
            .reshape(b, 10, 40, 5)
            .transpose(1, 2)
        )
        return (
            y[..., :2] * x[..., 4:5].clip(0, 1),
            0.15 + nn.functional.softplus(y[..., 2]),
            y[..., 3:].tanh(),
        )


def loss(net, x, base, y):
    d, s, u = net(x)
    p = base + d
    e = ((p - y) ** 2).sum(-1).add(0.0001).sqrt()
    own = t.cdist(p.flatten(0, 1), y.flatten(0, 1))
    identity = nn.functional.cross_entropy(
        -own.flatten(0, 1), t.arange(10).repeat(len(own) * 10 // 10)
    )
    physics = t.relu(p.diff(dim=1).norm(dim=-1) - 3.6).square().mean()
    # joint rank-one Gaussian over 20 coordinates per instant
    v = (u / s[..., None]).flatten(2)
    r = ((p - y) / s[..., None]).flatten(2)
    den = 1 + v.square().sum(-1)
    nll = (
        4 * s.log().sum(-1)
        + den.log()
        + r.square().sum(-1)
        - (r * v).sum(-1) ** 2 / den
    ).mean() / 40
    return (
        e.square().mean()
        + 0.2 * e.logsumexp(1).mean()
        + 0.3 * e.topk(4, dim=1).values.mean()
        + 0.2 * identity
        + 0.15 * physics
        + 0.15 * nll
    )


def dev(seed):
    z = np.load(os.environ["V25"] + "/M.npz")
    u = np.concatenate([z["initial"][:, None], z["x"]], 1)
    obs = u.copy()
    rng = np.random.default_rng(seed)
    obs[:, 1:][rng.random(obs[:, 1:].shape[:-1]) < 0.68] = np.nan
    for i in range(11):
        start = rng.integers(1, 69, len(u))
        obs[:, :, i][
            (np.arange(81) >= start[:, None])
            & (np.arange(81) < start[:, None] + rng.integers(4, 26, len(u))[:, None])
        ] = np.nan
    z, g = fill(obs, np.arange(81) * 5, grid)
    feat = features(z, g)
    y = u[:, grid // 5, :10] * 0.4 + u[:, grid // 5 + 1, :10] * 0.6
    return [t.from_numpy(a).float() for a in [feat, z[:, :, :10], y]]


if __name__ == "__main__":
    for seed in (17, 27, 41):
        t.manual_seed(seed)
        net = Net()
        opt = t.optim.AdamW(net.parameters(), lr=0.004)
        x, z, y = dev(seed)
        for ep in range(6):
            for ix in t.randperm(1000).split(40):
                opt.zero_grad()
                L = loss(net, x[ix], z[ix], y[ix])
                L.backward()
                t.nn.utils.clip_grad_norm_(net.parameters(), 2)
                opt.step()
            with t.no_grad():
                print(
                    seed,
                    ep,
                    L.item(),
                    loss(net, x[1000:], z[1000:], y[1000:]).item(),
                    flush=True,
                )
        t.save(net.state_dict(), D / f"net{seed}.pt")
