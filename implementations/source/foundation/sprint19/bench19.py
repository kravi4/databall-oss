from model19 import *
import subprocess


def latent(y, j, p, edge):
    # impute before scoring assignments. no target enters cost
    z = y.clone()
    z[t.arange(len(z)), :, j] = p
    d = z[:, :, 5:10]
    o = z[:, :, :5]
    delta = d[:, :, :, None] - o[:, :, None]
    cost = dist(delta) + dist(delta.diff(dim=1, prepend=delta[:, :1]))
    k = (-cost / 2).exp()
    k = t.cat([k, t.full_like(k[..., :1], 0.018)], 3)
    for _ in range(8):
        k = k / k.sum(3, True)
        k = t.cat([k[..., :5] / k[..., :5].sum(2, True).clamp_min(1.35), k[..., 5:]], 3)
    prob = k / k.sum(3, True)
    pick = prob.argmax(3)
    truth = F.one_hot(edge, 6).float()
    change = edge.diff(dim=1) != 0
    detected = pick.diff(dim=1) != 0
    timegrid = t.arange(39)[None, :, None, None]
    near = (
        (timegrid - t.arange(39))
        .abs()
        .masked_fill(~detected.transpose(1, 2)[:, None], 40)
        .amin(-1)
    )
    np.savez_compressed(L / "edges.npz", prob=prob, change=change, detected=detected)
    return dict(
        accuracy=(pick == edge).float().mean(),
        entropy=-(prob * prob.log()).sum(3).mean(),
        brier=(prob - truth).square().sum(3).mean(),
        unmatched=(pick[edge == 5] == 5).float().mean(),
        events=change.sum(),
        alarms=detected.sum(),
        within=(near[change] <= 2).float().mean(),
        seconds=near[change].float().mean() / 5,
    )


def gaps19(x, j):
    out = {}
    x = x[:120]
    j = j[:120]
    for k in range(1, 6):
        ids = (j // 5)[:, None] * 5 + (j[:, None] + t.arange(k)) % 5
        m = t.zeros(len(x), 11, dtype=t.bool).scatter_(1, ids, True)
        y = x.masked_fill(m[:, None, :, None], 0)
        opp = t.where((j < 5)[:, None, None, None], y[:, :, 5:10], y[:, :, :5])
        own = t.where((j < 5)[:, None, None, None], y[:, :, :5], y[:, :, 5:10])
        cost = dist(opp[:, :, :, None] - own[:, :, None])
        missing = (ids[:, :, None] % 5 == t.arange(5)).any(1)
        freedom = cost.masked_fill(missing[:, None, None], 40).amin(3)
        for gap in [False, True]:
            target = gathertracks(x, ids)
            logits = freedom[:, :, None] / 3
            if gap:
                anchors = target[:, [7, 32]]
                line = t.linspace(0, 1, 26)[None, :, None, None]
                interp = anchors[:, :1] * (1 - line) + anchors[:, 1:] * line
                logits = (
                    logits[:, 7:33]
                    - dist(interp[:, :, :, None] - opp[:, 7:33, None]) / 3
                )
                p = 0.5 * interp + 0.5 * (
                    logits.softmax(3)[..., None] * opp[:, 7:33, None]
                ).sum(3)
                a = target[:, 8:32]
                p = p[:, 1:-1]
            else:
                p = (
                    (logits.softmax(3)[..., None] * opp[:, :, None])
                    .sum(3)
                    .expand_as(target)
                )
                a = target
            if k == 1 and not gap:
                p = estimate(y, j, ["all"])["all"][:, :, None]
            cross = (a[:, :, 0, 0] - a[:, :, 1, 0]) if k > 1 else None
            sel = (
                (cross[:, 1:] * cross[:, :-1] < 0).any(1)
                if k > 1
                else t.zeros(len(a), dtype=t.bool)
            )
            out[f"{k}-{int(gap)}"] = dict(
                rmse=dist(p - a).square().mean().sqrt(),
                identity=metrics_id(p, a),
                cross=sel.sum(),
                crossID=metrics_id(p[sel], a[sel]) if sel.any() else None,
            )
    return out


@t.no_grad()
def evaluate(x, j, name, edge=None):
    y, m = observed(x, j, 0)
    start = time.monotonic()
    if edge is None:
        with np.load(K / f"{name}pred.npz") as z:
            prior, old = [t.tensor(z[k]) for k in ("prior", full)]
    else:
        a = infer(y, j)[0]
        prior = a[full]
        old = run(y, j, a["base"])[0][full]
    t1 = time.monotonic()
    preds = estimate(y, j, ["all"])
    t2 = time.monotonic()
    if edge is not None:
        preds.update(estimate(y, j, arms[:7] + arms[8:]))
    preds.update(prior=prior, old=old)
    elapsed = time.monotonic() - t1
    scores = {k: score(v, x, j) for k, v in preds.items()}
    assert all(np.isfinite(v).all() for v in scores.values())
    info = dict(
        n=len(j),
        metrics={k: agg(v[None]) for k, v in scores.items()},
        strict=int(scores["all"][:, 4].sum()),
        seconds=t2 - t1,
        controls=t1 - start,
        menu=elapsed,
    )
    err = dist(preds["all"] - at(x, j))
    if edge is not None:
        info["match"] = latent(y, j, preds["all"], edge)
        info["gaps"] = gaps19(x, j)
        info["sides"] = [agg(scores["all"][b.numpy()][None]) for b in (j < 5, j >= 5)]
    save(name, info)
    np.savez(L / f"{name}pred.npz", **preds)
    np.savez(L / f"{name}rows.npz", **scores)
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        L / f"vis{name}.npz",
        x=x[ids],
        old=scene("prior"),
        new=scene("all"),
        obs=y[ids].masked_fill(m[ids, :, :, None], t.nan),
        indices=ids,
    )
    print(name, info["metrics"]["all"], elapsed, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "source":
        for name in ["original", "transfer", "zone", "hard", "follow"]:
            evaluate(*read14(name)[:2], name)
    elif mode == "smoke":
        x, j, *_, edge = fixture(30, 1234)
        edge[:, 3, 1] = 5
        evaluate(x, j, "smoke", edge)
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        audit = json.loads(Path("evidence/audit.json").read_text())
        assert audit["maximum"] < 0.001 and audit["count"] >= 1000
        file = L / "G.npz"
        seal = json.loads(Path("evidence/seal.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (L / "opened").touch(exist_ok=False)
        with np.load(file) as z:
            x, j, edge = [t.tensor(z[k]) for k in ["x", "j", "edge"]]
        assert j.tolist() == seal["mask"]
        evaluate(x, j, "G", edge)
