from assignment import *

full = "ABCDEFG"
arms = list(
    dict.fromkeys(
        [
            "base",
            *full,
            *[full[:i] for i in range(2, 8)],
            *[full.replace(c, "") for c in full],
        ]
    )
)


def smooth(x):
    p = x.transpose(1, 2)
    return F.avg_pool1d(F.pad(p, (2, 2), mode="replicate"), 5, 1).transpose(1, 2)


@t.no_grad()
def make(y, m, j, net):
    n = len(y)
    q = at(anchor(y, m), j)
    h = at(m, j)
    T = t.arange(40)[None]
    live = (~m[:, :, :10]).float()
    mean = y[:, :, :10].sum(2) / live.sum(2, keepdim=True).clamp_min(1)
    mean = t.where((live.sum(2) == 0)[..., None], q, mean)
    attack = (mean[:, 0:30, 0].mean(1) > 47).float() * 2 - 1
    sign = t.stack([attack, t.ones_like(attack)], 1)[:, None]
    opp = t.where((j < 5)[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
    valid = t.where((j < 5)[:, None, None], live[:, :, 5:], live[:, :, :5])
    prob = net(y, m).softmax(-1)
    orphan = t.where(
        (j < 5)[:, None, None],
        prob[:, :, :, 5],
        (1 - (prob[:, :, :, :5] * live[:, :, 5:, None]).sum(2)).clamp_min(0),
    )
    # Unclaimed and separated from other players on the target team
    same = t.where((j < 5)[:, None, None, None], y[:, :, :5], y[:, :, 5:10])
    sameok = t.where((j < 5)[:, None, None], live[:, :, :5], live[:, :, 5:]) * (
        t.arange(5) != j[:, None, None] % 5
    )
    dist = t.cdist(opp, same).masked_fill(~sameok.bool()[:, :, None], 100).amin(-1)

    def agg(score):
        ww = score.masked_fill(valid == 0, -1e4).softmax(-1)
        return t.where(valid.sum(-1, keepdim=True) > 0, (opp * ww[..., None]).sum(2), q)

    relative = agg(dist.clamp_max(18) / 2)
    peer = agg(1.4 * orphan.clamp_min(0.0001).log() + dist.clamp_max(18) / 4)
    team = t.where(
        sameok.sum(2, keepdim=True) > 0,
        (same * sameok[..., None]).sum(2) / sameok.sum(2, keepdim=True).clamp_min(1),
        q,
    )
    last = t.where(h, -1, T).cummax(1).values
    idx = last.clamp_min(0)[..., None].expand_as(q)
    prevpos = t.where((last < 0)[..., None], q, q.gather(1, idx))
    v = velocity(q).gather(1, idx).clamp(-18, 18)
    age = (T - last).float()[..., None]
    drift = prevpos + v * (age * 0.2).clamp_max(0.8)
    fixed = at(anchor(y, m), t.where(j == 10, 0, (j + 5) % 10))
    ball = t.where(m[:, :, 10, None], mean, y[:, :, 10])
    hints = t.stack([prevpos, drift, team, relative, peer, fixed, ball], 2)
    hints = (hints - q[:, :, None]) * sign[:, :, None] / 15
    base = t.cat(
        [
            (q - t.tensor([47, 25])) * sign / 40,
            age / 40,
            h[..., None],
            (last >= 0)[..., None],
            (j < 5).float()[:, None, None].expand(n, 40, 1),
            (j == 10).float()[:, None, None].expand(n, 40, 1),
            T.expand(n, -1)[..., None] / 40,
        ],
        2,
    )
    return base, hints, q, sign, h


class Joint(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.encode = nn.Sequential(nn.Linear(20, 24), nn.SiLU(), nn.Linear(24, 16))
        self.predict = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 16))
        self.decoder = nn.Linear(16, 20)

    def forward(self, d):
        base, hints, q, sign, m = d
        pair = hints[:, :, 4] if "A" in self.c else hints[:, :, 3]
        fixed = hints[:, :, 3] if "B" in self.c else hints[:, :, 5]
        # avoid supplying any fixed pairing when equivariance is enabled
        f = t.cat([base, hints[:, :, :3].flatten(2), pair, fixed, hints[:, :, 6]], 2)
        h = self.encode(f)
        z = self.predict(t.cat([h, smooth(h), h.mean(1, keepdim=True).expand_as(h)], 2))
        out = self.decoder(z)
        alpha = out[:, :, :6].softmax(2)
        spatial = out[:, :, 6:8]
        cand = t.cat(
            [hints[:, :, :3], pair[:, :, None], fixed[:, :, None], spatial[:, :, None]],
            2,
        )
        center = (alpha[..., None] * cand).sum(2) if "C" in self.c else spatial
        paths = center[:, :, None] + out[:, :, 8:14].reshape(len(q), 40, 3, 2) * 0.35
        scale = 0.6 + F.softplus(out[:, :, 14:17]) * 5
        lg = out[:, :, 17:].mean(1)
        paths = q[:, :, None] + paths * sign[:, :, None] * 15
        if "D" in self.c:
            # Forward and reverse exponential messages. Reset state on a direct sighting.
            def scan(start, step):
                values = []
                p = paths[:, start]
                for i in range(start, start + step * 40, step):
                    p = t.where(
                        m[:, i, None, None],
                        0.55 * paths[:, i] + 0.45 * p,
                        q[:, i, None],
                    )
                    values.append(p)
                return t.stack(values[::step], 1)

            paths = (scan(0, 1) + scan(39, -1)) / 2
        return paths, scale, lg, z, alpha, f


def latent(z, u):
    def unit(x, k):
        return F.normalize(x.reshape(len(x), -1, k, x.shape[-1]).mean(2), dim=-1)

    return (
        sum((unit(z, k) - unit(u, k)).square().sum(-1).mean() for k in (1, 5, 40)) / 3
    )


def lossfn(net, teacher, d, y):
    mu, sd, l, z, alpha, f = net(d)
    m = d[-1]
    p = (mu * l.softmax(-1)[:, None, :, None]).sum(2)
    e = (p - y) / 15
    loss = e[m].square().mean() + 0.02 * e.diff(dim=1).abs().mean()
    if "D" in net.c:
        ll = (
            -0.5 * ((mu - y[:, :, None]) / sd[..., None]).square().sum(-1)
            - 2 * sd.log()
        )
        loss = (
            loss
            - 0.05
            * (
                ((ll * m[:, :, None]).sum(1) + l.log_softmax(-1)).logsumexp(-1)
                / m.sum(1)
            ).mean()
        )
    if "E" in net.c:
        with t.no_grad():
            clean = f.clone()
            clean[:, :, :2] = (y - t.tensor([47, 25])) * d[3] / 40
            clean[:, :, 3] = 0
            target = teacher(clean)
        zz = z.flatten(0, 1)
        zz = zz - zz.mean(0)
        cov = zz.T @ zz / len(zz)
        var = (0.4 - (cov.diag() + 1e-5).sqrt()).relu().mean()
        loss = (
            loss
            + 0.035 * latent(z, target)
            + 0.2 * var
            + 0.012 * (cov - t.diag(cov.diag())).square().sum() / 16
        )
    return loss, z


def prep(new, mode):
    if new:
        x, j = read(0)
    else:
        inputs.W = prev
        x, j = inputs.read(0)
        inputs.W = W
    x = x[:5000]
    j = j[:5000]
    r = t.arange(len(x))
    m = (t.arange(11)[None, None] == j[:, None, None]).expand(-1, 40, -1).clone()
    m[r % 5 == 1, :10] = False
    m[r % 5 == 2, :8] = False
    m[r % 5 == 2, 32:] = False
    m[r[r % 5 == 3], 8:32, (j[r % 5 == 3] + 5) % 10] = True
    if mode != "repair":
        idx = (r % 5 == 4) if mode == "pool" else (r >= 0)
        m[idx, :30] = False
        m[idx, 30:] = True
        j[idx] = (
            t.randperm(int(idx.sum()), generator=t.Generator().manual_seed(345)) % 11
        )
    y = x.masked_fill(m[..., None], 0)
    net = getnet(17)
    batches = [make(y[h], m[h], j[h], net) for h in r.split(250)]
    return [t.cat(z) for z in zip(*batches)] + [at(x, j)]


def fit(c, s, d, name):
    t.manual_seed(s)
    net = Joint(c)
    teacher = copy.deepcopy(net.encode).requires_grad_(False)
    opt = t.optim.AdamW(net.parameters(), lr=0.005)
    log = []
    st = time.monotonic()
    for epoch in range(3):
        for r in t.randperm(len(d[0])).split(160):
            inputs = [v[r] for v in d]
            loss, z = lossfn(net, teacher, inputs[:-1], inputs[-1])
            opt.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(
                net.parameters(), 1, error_if_nonfinite=True
            )
            assert grad > 0 and all(p.grad is None for p in teacher.parameters())
            opt.step()
            with t.no_grad():
                for a, b in zip(teacher.parameters(), net.encode.parameters()):
                    a.lerp_(b, 0.01)
            log.append([float(loss.detach()), float(grad)])
    path = W / f"{name}{s}.pt"
    t.save(
        dict(
            net=net.state_dict(),
            teacher=teacher.state_dict(),
            opt=opt.state_dict(),
            rng=t.get_rng_state(),
        ),
        path,
    )
    cp = Joint(c)
    cp.load_state_dict(t.load(path)["net"])
    assert t.equal(cp(inputs[:-1])[0], net(inputs[:-1])[0])
    return dict(
        name=name,
        seed=s,
        sec=time.monotonic() - st,
        diag=diagnostics(z.flatten(0, 1)),
        steps=log,
    )


if __name__ == "__main__":
    with open("evidence/fits.jsonl", "x") as fh:
        for g in [True, False]:
            for tag in ["repair", "pool", "forecast"]:
                if not g and tag == "forecast":
                    continue
                d = prep(g, tag)
                for c in (
                    [full]
                    if tag == "forecast"
                    else [
                        k
                        for k in arms
                        if ("G" in k) == g and ("F" in k) == (tag == "repair")
                    ]
                ):
                    for s in seeds:
                        r = fit(c, s, d, "future" if tag == "forecast" else c)
                        print(r["name"], s, r["sec"], flush=True)
                        print(json.dumps(r), file=fh, flush=True)
