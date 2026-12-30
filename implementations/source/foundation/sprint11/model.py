from inputs import *

F = nn.functional


def at(a, j):
    return a[t.arange(len(a)), :, j]


def features(y, m, b, j, ids=None):
    # ids are roster slot metadata; no actual assignment labels
    if ids is None:
        ids = t.arange(11)
    role = ids[j]
    N = len(y)
    q = at(b, j)
    miss = at(m, j)
    vel = t.diff(b, dim=1, prepend=b[:, :1]) * 5
    center = y.sum(2) / (~m).sum(2).clamp_min(1)[..., None]
    own = F.one_hot(role, 11).float()[:, None].expand(-1, 40, -1)
    clock = t.linspace(-1, 1, 40)[None, :, None].expand(N, -1, -1)
    base = t.cat([(q - 25) / 30, miss[..., None], clock], -1)
    # last observed anchor and finite difference, before current gap
    time = t.arange(40)[None, :]
    k = t.where(miss, -1, time).cummax(1).values
    two = (k >= 1) & ~miss.gather(1, (k - 1).clamp_min(0))
    v = at(vel, j).gather(1, k.clamp_min(0)[..., None].expand_as(q)) * two[..., None]
    init = t.cat([v / 18, (time - k)[..., None] / 40, (k >= 0)[..., None].float()], -1)
    delta = b - q[:, :, None]
    dist = delta.norm(dim=-1, keepdim=True)
    close = ((at(vel, j)[:, :, None] - vel) * delta).sum(-1, keepdim=True) / (dist + 1)
    team = ids[None, :] // 5 == role[:, None] // 5
    ball = (ids == 10)[None].expand(N, -1)
    groups = [team & ~ball, ~team & ~ball, ball]
    edge = t.cat([delta / 30, dist / 45, close / 20, (dist < 5).float(), vel / 18], -1)
    msgs = []
    for group in groups:
        live = group[:, None] & ~m & (ids[None, None] != role[:, None, None])
        weight = (-dist / 8).exp() * live[..., None]
        msgs.append((edge * weight).sum(2) / weight.sum(2).clamp_min(0.00001))
    # pregame same-role opponent is a heuristic proxy, not true assignment
    peer = t.where(role == 10, 0, (role + 5) % 10)
    other = at(b, ids.argsort()[peer])
    prior = t.cat([own, (other - q) / 30, (center - q) / 30, at(vel, j) / 20], -1)
    return t.cat([base, init, *msgs, prior], -1), q, miss


def logdensity(mu, s, u, w, target, mask):
    # independent branch score terms except shared rank-one covariance
    d = (target[:, :, None] - mu) / s
    v = u / s
    a = mask[:, :, None, None]

    def red(x):
        return (x * a).sum((1, 3))

    h = 1 + red(v.square())
    return (
        -0.5
        * (
            red(d.square())
            - red(d * v).square() / h
            + red(2 * s.log() + 1.837877)
            + h.log()
        ),
        w,
    )


class Rel(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.code = code
        keep = t.ones(46)
        for c, start, end in [("A", 4, 8), ("B", 8, 29), ("D", 29, 46)]:
            if c not in code:
                keep[start:end] = 0
        for n, tag in enumerate(["-team", "-opp", "-ball"]):
            if tag in code:
                keep[8 + 7 * n : 15 + 7 * n] = 0
        self.register_buffer("keep", keep)
        self.enc = nn.Sequential(
            nn.Linear(46, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.joint = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 24))
        self.out = nn.Linear(24, 18)
        self.logit = nn.Linear(24, 3)

    def forward(self, a, q):
        h = self.enc(a * self.keep)
        act = h.reshape(-1, 8, 5, 24).mean(2).repeat_interleave(5, 1)
        g = h.mean(1, keepdim=True).expand_as(h)
        z = self.joint(t.cat([h, act, g], -1))
        o = self.out(z).reshape(-1, 40, 3, 6)
        mu = q[:, :, None] + o[..., :2] * 15
        scale = 0.5 + F.softplus(o[..., 2:4]) * 8
        factor = o[..., 4:] * 3
        return mu, scale, factor, self.logit(z.mean(1)), z


def latent(z, u):
    return (
        sum(
            (
                F.normalize(z.reshape(len(z), -1, k, 24).mean(2), dim=-1)
                - F.normalize(u.reshape(len(z), -1, k, 24).mean(2), dim=-1)
            )
            .square()
            .sum(-1)
            .mean()
            for k in [1, 5, 40]
        )
        / 3
    )


codes = (
    ["base", "A", "B", "C", "D", "E", "F", "AB", "ABC", "ABCD", "ABCDE", "ABCDEF"]
    + ["ABCDEF".replace(c, "") for c in "ABCDE"]
    + ["ABCDEF-" + g for g in ("team", "opp", "ball")]
)


def prepare():
    x, j = read(0)
    y, m = view(x, j, "train")
    a, q, w = features(y, m, anchor(y, m, train=True), j)
    clean = features(x, t.zeros_like(m), x, j)[0]
    assert t.isfinite(a).all()
    return a, q, w, at(x, j), clean


def fit(data, code, seed):
    t.manual_seed(seed)
    net = Rel(code)
    teacher = copy.deepcopy(net.enc).requires_grad_(False)
    opt = t.optim.AdamW(net.parameters(), lr=0.004)
    st = time.monotonic()
    logs = []
    for epoch in range(3):
        idx = t.randperm(len(data[0]))
        if "F" in code:
            idx = idx[t.argsort(data[2][idx].sum(1), stable=True)]
        for ix in idx.split(128):
            a, q, m, y, clean = [s[ix] for s in data]
            mu, s, u, w, z = net(a, q)
            pred = (mu * w.softmax(1)[:, None, :, None]).sum(2)
            delta = pred - y
            loss = (delta[m] / 15).square().mean()
            if "C" in code:
                ll, _ = logdensity(mu, s, u, w, y, m)
                loss = (
                    loss
                    - 0.25 * ((ll + w.log_softmax(1)).logsumexp(1) / m.sum(1)).mean()
                )
            if "D" in code:
                pos = t.where(m[..., None], pred, q)
                v = pos.diff(dim=1) * 5
                other = q + a[..., 40:42] * 30
                loss = (
                    loss
                    + 0.02 * (v.diff(dim=1).norm(dim=-1) * 5 - 32).relu().mean() / 32
                    + 0.05 * delta.diff(dim=1).abs().mean() / 4
                    + 0.1
                    * ((pos - other).norm(dim=-1) - (y - other).norm(dim=-1))
                    .abs()
                    .mean()
                    / 15
                )
            if "E" in code:
                target = teacher(clean * net.keep)
                loss = loss + 0.04 * latent(z, target)
            opt.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(
                net.parameters(), 1, error_if_nonfinite=True
            )
            assert grad > 0 and all(p.grad is None for p in teacher.parameters())
            opt.step()
            with t.no_grad():
                for p, b in zip(teacher.parameters(), net.enc.parameters()):
                    p.lerp_(b, 0.01)
            logs.append([float(loss.detach()), float(grad)])
    diag = diagnostics(z.flatten(0, 1))
    path = W / f"{code}{seed}.pt"
    t.save(
        dict(
            model=net.state_dict(),
            teacher=teacher.state_dict(),
            optimizer=opt.state_dict(),
            rng=t.get_rng_state(),
        ),
        path,
    )
    net2 = Rel(code)
    net2.load_state_dict(t.load(path)["model"])
    assert t.equal(net(a, q)[0], net2(a, q)[0])
    return dict(
        code=code,
        seed=seed,
        seconds=time.monotonic() - st,
        diag=diag,
        collapse=diag[0] < 1e-5 or diag[1] < 2,
        steps=logs,
    )


if __name__ == "__main__":
    d = prepare()
    with open("evidence/history.jsonl", "x") as f:
        for code in codes:
            for seed in seeds:
                r = fit(d, code, seed)
                print(code, seed, r["seconds"], r["diag"], flush=True)
                print(json.dumps(r), file=f, flush=True)
