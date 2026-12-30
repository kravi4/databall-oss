from infer23 import *


def classify(a, y):
    pred = a.argmax(-1)
    dim = a.shape[-1]
    cm = np.bincount((y * dim + pred).ravel(), minlength=dim**2).reshape(dim, dim)
    pr = cm.diagonal() / cm.sum(0).clip(1)
    rc = cm.diagonal() / cm.sum(1).clip(1)
    conf = a.max(-1)
    ok = pred == y
    bins = (conf * 10).astype(int).clip(0, 9)
    ece = sum(abs(((ok - conf) * (bins == i)).mean()) for i in range(10))
    return dict(
        macro=(2 * pr * rc / (pr + rc).clip(1e-9)).mean(),
        precision=pr.tolist(),
        recall=rc.tolist(),
        acc=ok.mean(),
        ece=ece,
        brier=((a - np.eye(dim)[y]) ** 2).sum(-1).mean(),
        cm=cm.tolist(),
    )


def actions(a, u, z):
    y = z["event"]
    edge = z["edge"]
    d = classify(a, y)
    d["links"] = classify(u, edge)
    for label, truth, pred in [
        ("events", y, a.argmax(2)),
        ("participants", edge, u.argmax(3)),
    ]:
        t0 = truth[:, 1:] != truth[:, :-1]
        p = pred[:, 1:] != pred[:, :-1]
        near = lambda x: np.logical_or.reduce(
            [
                np.pad(x, [(0, 0), (2, 2)] + [(0, 0)] * (x.ndim - 2))[:, i : i + 39]
                for i in range(5)
            ]
        )
        d[label] = [int(t0.sum()), int(p.sum()), near(p)[t0].mean(), near(t0)[p].mean()]
    for tag, v in [
        ("static", np.zeros_like(y, bool)),
        ("always", np.ones_like(y, bool)),
        ("conditional", a[:, :, 1] + a[:, :, 3] > 0.5),
    ]:
        truth = np.isin(y, [1, 3])
        d[tag] = [int((~truth & v).sum()), int((truth & ~v).sum())]
    return d


def sample(ms, ctx, a, full):
    results = {}
    for i in range(0, len(a), 60):
        for label, p in zip(
            ["vae", "flow"], draw(ms, tuple(x[i : i + 60] for x in ctx), 64, 17 + i)
        ):
            for k in [8, 32, 64]:
                q = p[:, :k]
                dist = lambda x: np.sqrt((x**2).sum(-1).mean((2, 3)))
                err = q - a[i : i + 60, None]
                r = dist(err)
                hits = (norm(err) <= 5).mean((2, 3))
                # unbiased spread via independent adjacent draws
                spread = dist(q[:, ::2] - q[:, 1::2]).mean(1)
                selected = dist(q - q.mean(1, keepdims=True)).argmin(1)
                chosen = hits[np.arange(len(q)), selected]
                v = np.stack(
                    [
                        chosen,
                        (chosen == 1),
                        hits.max(1),
                        (hits.max(1) == 1),
                        hits.max(1) - chosen,
                        spread,
                        r.mean(1) - spread * 0.5,
                    ],
                    1,
                )
                results.setdefault(label + str(k), []).append(v)
            if full:
                np.save(Q / f"{label}{i}.npy", p.astype("f"))
    rows = {k: np.concatenate(v) for k, v in results.items()}
    if full:
        np.savez(Q / "sampling.npz", **rows)
    return {k: v.mean(0).tolist() for k, v in rows.items()}


def bench(z, full):
    ms = models()
    x = z["x"]
    b = z["pre"]
    h = z["hist"]
    c = z["call"]
    rows = {}
    pred = {}
    res = {}

    def rec(key, p):
        assert p.shape == truth.shape
        r, m = score(p, truth, c)
        if p.shape[2] == 2:
            m["idf"] = old.metrics_id(t.tensor(p), t.tensor(truth))[1]
        m["count"] = int(r[:, 2].sum())
        m["rot"] = int(r[c == 3, 2].sum())
        pred[key] = p
        rows[key] = r
        res[key] = m

    s = z["ids"][:, :1]
    y = mask(x, s)
    truth = take(x, s)
    yt = t.tensor(y)
    j = t.tensor(s[:, 0])
    abc = old.frozen(yt, j)
    rec("s19", abc[1].numpy()[:, :, None])
    rec("s21", old.route(yt, j, abc)[0]["all"].numpy()[:, :, None])
    dy = base(y, s)
    st = base(y, s, branch=False)
    rec("s22", dy)
    a, u = signals(ms[0], y, s, st)
    rec("s23", combine(st, dy, a, u, s))
    print("singles", flush=True)
    s = z["ids"][:, :2]
    y = mask(x, s)
    truth = take(x, s)
    for tag, pre, hist in [("cold", None, None), ("pre", b, None), ("game", b, h)]:
        prev = old.propose(
            t.tensor(y),
            t.tensor(s),
            None if pre is None else t.tensor(pre),
            None if hist is None else t.tensor(hist),
        )[0]
        rec("21" + tag, prev[:, 0].numpy())
        dy = base(y, s, pre, hist)
        rec("22" + tag, dy)
        if tag != "game":
            st = base(y, s, pre, branch=False)
            a, u = signals(ms[0], y, s, st)
            rec("23" + tag, combine(st, dy, a, u, s))
            if tag == "pre":
                static, dynamic = st, dy
    print("controls", flush=True)
    rec("fixed", static)
    rec("unconditional", dynamic)
    outputs, a, u, ctx = infer(ms, y, s, b, h, static, dynamic)
    for k, p in outputs.items():
        rec(k, p)
    if full:
        np.savez(Q / "belief.npz", action=a, link=u)
    res["classification"] = actions(a, u, z)
    res["samples"] = sample(ms[1], ctx, truth, full)
    print("generator", flush=True)
    for lag in [0, 5]:
        st = base(y, s, b, lag=lag, branch=False)
        dy = base(y, s, b, lag=lag)
        aa, uu = signals(ms[0], y, s, st)
        rec("lag" + str(lag), combine(st, dy, aa, uu, s, history(y, s, b, h)))
    swap = b.copy()
    swap[np.arange(len(s))[:, None], :, s] = b[
        np.arange(len(s))[:, None], :, s[:, ::-1]
    ]
    for tag, bb, hh in [
        ("swap", swap, h),
        ("shuffled", b, np.roll(h, 1, 0)),
        ("three", b, h[:, -3:]),
    ]:
        st, dy = (
            (base(y, s, bb, branch=False), base(y, s, bb))
            if tag == "swap"
            else (static, dynamic)
        )
        rec(tag, infer(ms, y, s, bb, hh, st, dy)[0]["full"])
    # invalidate history on roster change
    cold = combine(static, dynamic, a, u, s)
    assert np.array_equal(cold, pred["23pre"])
    names = z["roster"]

    def reset(support):
        valid = (support == names).all(1)
        return np.where(valid[:, None, None, None], outputs["full"], cold)

    assert np.array_equal(reset(names), outputs["full"])
    changed = names.copy()
    changed[:, 0] = -1
    assert np.array_equal(reset(changed), cold)
    rec("reset", reset(changed))
    ci = {}
    idx = np.random.default_rng(41).integers(len(s), size=(5000, len(s)))
    for key in ["21game", "22game"]:
        for j, tag in [(1, "named"), (2, "strict")]:
            d = rows["full"][:, j] - rows[key][:, j]
            ci[key + tag] = [
                d.mean(),
                *np.quantile(d[idx].mean(1), [0.00625, 0.99375]),
                3.34 * d.std() / np.sqrt(len(d)),
            ]
    res["paired"] = ci
    if full:
        np.savez(Q / "pred.npz", **pred)
        np.savez(Q / "rows.npz", **rows)
        save("results", res)
    else:
        print(res["full"])


if __name__ == "__main__":
    if sys.argv[1] == "final":
        for key in ["design", "lock"]:
            subprocess.run(
                ["shasum", "-a", "256", "-c", "evidence/" + key + ".sha256"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        f = Q / "K.npz"
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            == json.loads(Path("evidence/seal.json").read_text())["sha"]
        )
        (Q / "opened").touch(exist_ok=False)
        bench(load(f), True)
    else:
        z = {k: v[950:1010] for k, v in load(O / "J.npz").items()}
        z["event"] = labels(z["edge"])
        bench(z, False)
