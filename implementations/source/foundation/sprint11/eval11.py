from model import *


def classical(y, m, b):
    # Batched constant velocity Kalman recursion, common scalar gain per axis
    n = len(y)
    P = t.diag(t.tensor([500.0, 100.0])).expand(n, 11, 2, 2)
    A = t.tensor([[1.0, 0.2], [0.0, 1.0]])
    Q = t.diag(t.tensor([0.1, 5.0]))
    last = t.tensor([47.0, 25.0]).expand(n, 11, 2)
    s = t.stack((last, last * 0), 2)
    vx = last * 0
    tick = m[:, 0].float() * 0 - 1
    hold = []
    cv = []
    kf = []
    cov = []
    for i in range(40):
        seen = ~m[:, i]
        dt = i - tick
        vx = t.where(
            (seen & (tick >= 0))[..., None], (y[:, i] - last) / dt[..., None], vx
        )
        tick = t.where(seen, i, tick)
        last = t.where(seen[..., None], y[:, i], last)
        hold.append(last)
        cv.append(last + vx * (i - tick)[..., None])
        s = A @ s
        P = A @ P @ A.T + Q
        K = P[..., 0] / (P[..., 0, 0:1] + 0.25) * seen[..., None]
        s = s + K[..., None] * (y[:, i] - s[:, :, 0])[:, :, None]
        P = P - K[..., None] * P[:, :, 0:1]
        kf.append(s)
        cov.append(P)
    smooth = [s[:, :, 0]]
    for i in range(38, -1, -1):
        G = cov[i] @ A.T @ t.linalg.inv(A @ cov[i] @ A.T + Q)
        s = kf[i] + G @ (s - A @ kf[i])
        smooth.append(s[:, :, 0])
    linear = t.where(m.all(1)[:, None, :, None], t.tensor([47.0, 25.0]), b)
    return dict(
        anchor=b,
        linear=linear,
        hold=t.stack(hold, 1),
        CV=t.stack(cv, 1),
        filter=t.stack(kf, 1)[:, :, :, 0],
        smooth=t.stack(smooth[::-1], 1),
    )


def metrics(p, x, m, start=0):
    d = (p - x).norm(dim=-1)
    mask = m.clone()
    mask[:, :start] = False

    def mean(v):
        return (v * mask).sum((1, 2)) / mask.sum((1, 2))

    end = t.where(mask, t.arange(40)[None, :, None], -1).amax(1)
    final = d.gather(1, end.clamp_min(0)[:, None]).squeeze(1)
    speed = p.diff(dim=1, prepend=p[:, :1]).norm(dim=-1) * 5
    bad = (
        (speed > t.tensor([18.01] * 10 + [70.01]))
        | (p < 0).any(-1)
        | (p > t.tensor([94, 50])).any(-1)
    )
    return t.stack(
        [
            mean(d.square()),
            mean(d),
            (final * (end >= 0)).sum(1) / (end >= 0).sum(1),
            mean(d <= 5),
            ((d <= 5) | ~mask).all(2).all(1),
            mean(bad),
        ],
        1,
    ).numpy()


def load(k, s):
    prev = k in ["frozen", "refit", "supervised"]
    net = Net() if prev else Rel(k)
    file = (
        old if k in ("frozen", "supervised") else W
    ) / f'{"JEPA" if k=="frozen" else k}{s}.pt'
    net.load_state_dict(t.load(file)["model"])
    return net.eval()


def distribution(mu, scale, u, w, x, m):
    ll, _ = logdensity(mu, scale, u, w, x, m)
    pr = w.softmax(1)
    avg = (pr[:, None, :, None] * mu).sum(2)
    sd = (
        (
            pr[:, None, :, None]
            * (scale.square() + u.square() + (mu - avg[:, :, None]).square())
        ).sum(2)
    ).sqrt()
    # Conservative simultaneous per-track band uses max standardized absolute residual
    ratio = (((x - avg).abs() / sd) * m[..., None]).flatten(1).amax(1)
    err = ((mu - x[:, :, None]).square().sum(-1) * m[..., None]).sum(1) / m.sum(
        1, keepdim=True
    )
    return t.stack(
        [
            -(ll + w.log_softmax(1)).logsumexp(1) / m.sum(1),
            ratio,
            (sd * m[..., None]).sum((1, 2)) / (2 * m.sum(1)),
            err.amin(1),
            err.gather(1, w.argmax(1, keepdim=True))[:, 0],
            mu.std(2).norm(dim=-1).mean(1),
        ],
        1,
    ).numpy()


@t.no_grad()
def evaluate(split, mode):
    if split == 10:
        z = np.load(old / "2.npz")
        x = t.tensor(z["x"])
        y = t.tensor(z["observed"][0])
        m = y[..., 0].isnan()
        y = y.nan_to_num()
        j = m[:, :, :10].all(1).long().argmax(1)
    else:
        x, j = read(split)
        y, m = view(x, j, mode)
    b = anchor(y, m)
    n = len(y)
    result = {}
    times = {}
    pics = dict(x=x[:2], obs=y.masked_fill(m[..., None], t.nan)[:2])
    start = time.monotonic()
    for k, p in classical(y, m, b).items():
        if mode == "future" and k in ["linear", "smooth"]:
            continue
        result[k] = np.stack([metrics(p, x, m)])
    times["classical"] = time.monotonic() - start
    r, slot = t.where(m.any(1))
    idx = t.arange(len(r))
    feats = [features(y[r[h]], m[r[h]], b[r[h]], slot[h]) for h in idx.split(512)]
    a, q, w = [t.cat(seq) for seq in zip(*feats)]
    arms = ["frozen", "supervised", "refit"] + (
        codes if mode == "0" else ["ABCDEF", "BCDEF", "ABCDE"]
    )
    for k in arms:
        st = time.monotonic()
        scores = []
        matched = []
        prob = []
        paths = []
        for seed in seeds:
            net = load(k, seed)
            if isinstance(net, Net):
                p = t.cat([net(y[h], m[h], b[h])[0] for h in t.arange(n).split(64)])
                if split == 10 and k == "frozen":
                    assert np.allclose(
                        p,
                        np.load(old / "pred20.npz")["JEPA"][seeds.index(seed)],
                        atol=1e-4,
                    )
            else:
                mu, s, u, logits, _ = net(a, q)
                joint = t.zeros(n, 3).index_add_(0, r, logits) / t.bincount(r)[:, None]
                pred = (mu * joint[r].softmax(1)[:, None, :, None]).sum(2)
                p = y.clone()
                p[r, :, slot] = t.where(w[..., None], pred, q)
                if k == "ABCDEF" and mode == "0":
                    prob.append(distribution(mu, s, u, logits, at(x, j), w))
                    paths.append(mu.numpy())
            if seed == 17 and k in ["ABCDEF", "frozen"]:
                pics[k] = p[:2]
            assert t.isfinite(p).all()
            scores.append(metrics(p, x, m))
            if mode.isdigit():
                matched.append(metrics(p, x, m, 20))
            if k in ("ABCDEF", "frozen"):
                np.save(W / f"{split}_{mode}_{k}_{seed}.npy", p.numpy())
        result[k] = np.stack(scores)
        if matched:
            result[k + "@20"] = np.stack(matched)
        if prob:
            np.savez(W / f"prob{split}.npz", stats=prob, paths=paths)
        times[k] = time.monotonic() - st
    np.savez(W / f"scores{split}_{mode}.npz", **result)
    np.savez(W / f"viz{split}_{mode}.npz", **pics)
    return times


if __name__ == "__main__":
    times = {}
    for i, mode in [(10, "legacy"), (1, "0")] + [
        (2, v) for v in ["0", "2", "5", "10", "20", "mixed", "future"]
    ]:
        times[str(i) + mode] = evaluate(i, mode)
        dump("runtime", times)
        print(i, mode, flush=True)
