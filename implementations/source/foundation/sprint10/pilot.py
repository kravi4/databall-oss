from sim import *
import torch as t, torch.nn as nn, copy, time

t.set_num_threads(3)
t.use_deterministic_algorithms(True)
seeds = [17, 27, 41]


def controls(y, f):
    T, N = y.shape[:2]
    valid = np.isfinite(y[..., 0])
    prior = np.array([47.0, 25.0])
    A = np.eye(2)
    A[0, 1] = 0.2
    H = np.array([1.0, 0])
    out = {
        k: np.zeros_like(y)
        for k in (
            ["hold", "velocity", "filter"]
            if f
            else ["hold", "velocity", "filter", "linear", "smooth"]
        )
    }
    for j in range(N):
        seen = np.flatnonzero(valid[:, j])
        a = y[:, j]
        if not f:
            out["linear"][:, j] = (
                np.column_stack(
                    [np.interp(np.arange(T), seen, a[seen, k]) for k in range(2)]
                )
                if len(seen)
                else prior
            )
        states = []
        cov = []
        p = np.diag([500.0, 100])
        s = np.vstack([prior, [0.0, 0.0]])
        hist = []
        Q = np.diag([0.1, 5.0])
        for i in range(T):
            if valid[i, j]:
                hist.append(i)
            last = a[hist[-1]] if hist else prior
            out["hold"][i, j] = last
            out["velocity"][i, j] = (
                last
                if len(hist) < 2
                else last
                + (i - hist[-1]) * (last - a[hist[-2]]) / (hist[-1] - hist[-2])
            )
            s = A @ s
            p = A @ p @ A.T + Q
            if valid[i, j]:
                K = p[:, 0] / (p[0, 0] + 0.25)
                s = s + np.outer(K, a[i] - s[0])
                p = p - np.outer(K, p[0])
            states.append(s)
            cov.append(p)
            out["filter"][i, j] = s[0]
        if not f:
            out["smooth"][-1, j] = s[0]
            for i in range(T - 2, -1, -1):
                G = cov[i] @ A.T @ np.linalg.inv(A @ cov[i] @ A.T + Q)
                s = states[i] + G @ (s - A @ states[i])
                out["smooth"][i, j] = s[0]
    return out


def anchor(y):
    a = np.zeros_like(y)
    frame = np.nansum(y, axis=1) / np.where(
        np.isfinite(y).sum(1) > 0, np.isfinite(y).sum(1), np.nan
    )
    for j in range(11):
        w = np.flatnonzero(np.isfinite(y[:, j, 0]))
        for k in range(2):
            a[:, j, k] = (
                np.interp(np.arange(40), w, y[w, j, k])
                if len(w)
                else np.nan_to_num(frame[:, k], nan=[47, 25][k])
            )
    return a


def data(i):
    z = np.load(O / f"{i}.npz")
    y = z["observed"].reshape(-1, 40, 11, 2)
    return tuple(
        map(
            t.tensor,
            [
                np.tile(z["x"], (2, 1, 1, 1)),
                np.nan_to_num(y),
                np.isnan(y[..., 0]),
                np.stack(list(map(anchor, y))),
            ],
        )
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 24)
        self.slot = nn.Parameter(t.randn(11, 24) * 0.1)
        self.clock = nn.Parameter(t.randn(40, 1, 24) * 0.1)

        def block():
            return nn.TransformerEncoderLayer(24, 3, 48, 0.0, batch_first=True)

        self.space = block()
        self.time = block()

    def forward(self, y, m):
        q = self.lin(t.cat([y / 50, m[..., None]], -1)) + self.slot + self.clock
        q = self.space(q.flatten(0, 1)).reshape_as(q).transpose(1, 2)
        return self.time(q.flatten(0, 1)).reshape_as(q).transpose(1, 2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.predict = nn.Sequential(
            nn.Linear(26, 48), nn.GELU(), nn.Linear(48, 24), nn.LayerNorm(24)
        )
        self.head = nn.Linear(24, 2)

    def forward(self, y, m, b):
        h = self.encoder(y, m)
        z = self.predict(t.cat([h, b / 50], -1))
        return t.where(m[..., None], b + 5 * self.head(z), y), z


def diagnostics(z):
    z = z.detach()
    v = z.var(0).mean()
    sv = t.linalg.svdvals(z - z.mean(0)).square()
    p = sv / sv.sum().clamp_min(1e-9)
    return [v.item(), (-t.xlogy(p, p).sum()).exp().item()]


def train(seed, kind, d):
    t.manual_seed(seed)
    net = Net()
    teacher = copy.deepcopy(net.encoder).requires_grad_(False)
    opt = t.optim.AdamW(net.parameters(), lr=0.0003)
    log = []
    start = time.perf_counter()
    for epoch in range(4):
        for ix in t.randperm(len(d[0])).split(16):
            x, y, m, b = [z[ix] for z in d]
            pred, z = net(y, m, b)
            with t.no_grad():
                target = teacher(x, t.zeros_like(m))
            l = (
                (nn.functional.normalize(z[m]) - nn.functional.normalize(target[m]))
                .abs()
                .mean()
            )
            pos = ((pred - x)[m] / 10).square().mean()
            diff = pred.diff(dim=1) * 5
            vel = ((diff - x.diff(dim=1) * 5)[m[:, 1:] | m[:, :-1]] / 20).abs().mean()
            phys = (t.relu(diff[:, :, :10].norm(dim=-1) - 18) / 18).mean() + (
                (t.relu(-pred) + t.relu(pred - t.tensor([94, 50]))) / 20
            ).mean()
            loss = (
                (kind != "supervised") * 0.5 * l
                + pos
                + 0.1 * vel
                + 0.1 * (kind != "noPhysics") * phys
            )
            opt.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            assert grad > 0 and all(p.grad is None for p in teacher.parameters())
            opt.step()
            with t.no_grad():
                for a, c in zip(teacher.parameters(), net.encoder.parameters()):
                    a.lerp_(c, 0.01)
            log.append([float(w.detach()) for w in [loss, l, pos, vel, phys, grad]])
        assert time.perf_counter() - start < 180
    path = O / f"{kind}{seed}.pt"
    t.save(
        dict(
            model=net.state_dict(),
            teacher=teacher.state_dict(),
            optimizer=opt.state_dict(),
            rng=t.get_rng_state(),
            epoch=4,
        ),
        path,
    )
    net.eval()
    restored = Net().eval()
    restored.load_state_dict(t.load(path)["model"])
    with t.no_grad():
        assert t.equal(net(y, m, b)[0], restored(y, m, b)[0])
        diag = [diagnostics(w[m]) for w in (target, z)]
        assert diagnostics(t.ones(100, 24))[0] == 0
    return dict(
        kind=kind,
        seed=seed,
        seconds=time.perf_counter() - start,
        log=log,
        diagnostics=diag,
        collapse=any(v < 1e-5 or r < 2 for v, r in diag),
    )


if __name__ == "__main__":
    d = data(0)
    runs = []
    for seed in seeds:
        for k in ["JEPA", "supervised", "noPhysics"]:
            r = train(seed, k, d)
            runs.append(r)
            print(seed, k, r["seconds"], r["diagnostics"], flush=True)
            Path("evidence/training.json").write_text(json.dumps(runs))
