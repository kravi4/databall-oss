from route21 import *
import joint20 as priorjoint
import subprocess


def diagnostics(P, A, w, edge, a, call, scores):
    choice = P.argmax(3)
    klass = A.argmax(2)
    cm = t.bincount((a * 6 + klass).flatten(), minlength=36).reshape(6, 6)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)

    def timing(actual, pred):
        event = actual.diff(dim=1) != 0
        alarm = pred.diff(dim=1) != 0
        g = t.arange(39)
        near = (
            (g[:, None, None] - g)
            .abs()
            .masked_fill(~alarm.transpose(1, 2)[:, None], 40)
            .amin(3)
        )
        return dict(
            events=event.sum(),
            alarms=alarm.sum(),
            within=(near[event] <= 2).float().mean(),
            seconds=near[event].float().mean() / 5,
        )

    confidence = P.amax(3)
    ok = choice == edge
    ece = sum(
        ((ok.float() - confidence) * ((confidence * 10).long().clamp_max(9) == i))
        .mean()
        .abs()
        for i in range(10)
    )
    result = dict(
        accuracy=ok.float().mean(),
        null=(choice == 5).float().mean(),
        trueNull=(edge == 5).float().mean(),
        nullPrecision=ok[choice == 5].float().sum() / (choice == 5).sum().clamp_min(1),
        falseNull=((choice == 5) & (edge != 5)).sum(),
        nullRecall=ok[edge == 5].float().mean(),
        brier=(P - F.one_hot(edge, 6)).square().sum(3).mean(),
        ece=ece,
        macro=f1.mean(),
        confusion=cm,
        assignment=timing(edge, choice),
        events=timing(a[:, :, None], klass[:, :, None]),
        weights=w.mean(0),
        by={
            str(i): {k: agg(s[(call == i).numpy()][None]) for k, s in scores.items()}
            for i in range(1, 5)
        },
    )
    np.savez_compressed(N / "latent.npz", prob=P, activity=A, weights=w)
    return result


def jointscore(x, ids, pre, hist, xx):
    priorjoint.M = N
    old = priorjoint.joint20(x, ids, xx)
    n = len(ids)
    r = t.arange(n)
    out = {}
    for k in range(1, 6):
        s = ids[:, :k]
        a = gathertracks(x, s)
        mask = t.zeros(n, 11, dtype=t.bool).scatter_(1, s, True)
        y = x.masked_fill(mask[:, None, :, None], 0)
        assert t.equal(
            y,
            x.masked_fill(mask[:, None, :, None], 777.0).masked_fill(
                mask[:, None, :, None], 0
            ),
        )
        prev = pre.clone()
        prev.scatter_(
            2, s[:, None, :, None].expand(-1, 8, -1, 2), gathertracks(pre, s.flip(1))
        )
        cases = [
            ("cold", None, None),
            ("pre", pre, None),
            ("support", None, hist),
            ("both", pre, hist),
            ("shuffled", None, hist.roll(1, 0)),
            ("swap", prev, None),
            ("heuristic", pre, None),
            ("XX", None, None),
        ]
        for name, b, h in cases:
            if name == "XX":
                paths = t.tensor(np.load(N / f"joint{k}-0.npz")["paths"])
                prob = t.ones(n, 1)
                order = t.zeros(n, 1, dtype=t.long)
            else:
                paths, prob, order = propose(y, s, b, h, name != "heuristic")
            err = dist(paths - a[:, None])
            mse = err.square().mean((2, 3))
            hits = (err <= 5).float().mean((2, 3))
            m = hits[:, 0]
            key = f"{k}-{name}"
            out[key] = dict(
                named=m.mean(),
                strict=(m == 1).float().mean(),
                rmse=mse[:, 0].mean().sqrt(),
                identity=metrics_id(paths[:, 0], a),
                oracle=hits.amax(1).mean(),
                regret=(hits.amax(1) - m).mean(),
                entropy=-(prob * prob.clamp_min(1e-12).log()).sum(1).mean(),
            )
            np.savez_compressed(
                N / f"paths{key}.npz", paths=paths, prob=prob, order=order, hits=hits
            )
    return out


@t.no_grad()
def evaluate(x, j, name, labels=None):
    y, m = observed(x, j, 0)
    start = time.monotonic()
    if labels is None:
        with np.load(M / f"{name}pred.npz") as z:
            abc = [t.tensor(z[k]) for k in ("prior", "old", "all")]
    else:
        abc = frozen(y, j)
    split = time.monotonic()
    preds, P, A, w = route(y, j, abc)
    preds.update(prior=abc[0], old=abc[1], xx=abc[2])
    elapsed = time.monotonic() - split
    scores = {k: score(v, x, j) for k, v in preds.items()}
    assert all(np.isfinite(v).all() for v in scores.values())
    info = dict(
        n=len(j),
        metrics={k: agg(v[None]) for k, v in scores.items()},
        strict=int(scores["all"][:, 4].sum()),
        seconds=elapsed,
        controls=split - start,
        weights=w.mean(0),
    )
    err = dist(preds["all"] - at(x, j))
    if labels is not None:
        edge, a, call, ids, pre, hist = labels
        info["match"] = diagnostics(P, A, w, edge, a, call, scores)
        t0 = time.monotonic()
        info["joint"] = jointscore(
            x[:120], ids[:120], pre[:120], hist[:120], abc[2][:120]
        )
        info["jointSeconds"] = time.monotonic() - t0
    save(name, info)
    np.savez(N / f"{name}pred.npz", **preds)
    np.savez(N / f"{name}rows.npz", **scores)
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        N / f"vis{name}.npz",
        x=x[ids],
        old=scene("xx"),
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
        x, j, a, e, ids, c = data()
        evaluate(
            x[:32],
            j[:32],
            "smoke",
            (
                e[:32],
                a[:32],
                c[:32],
                ids[:32],
                x[32:64, :8],
                x[64:160].reshape(32, 3, 40, 11, 2),
            ),
        )
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        audit = json.loads(Path("evidence/audit.json").read_text())
        assert audit["maximum"] < 0.001 and audit["count"] >= 1000
        file = N / "I.npz"
        seal = json.loads(Path("evidence/seal.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (N / "opened").touch(exist_ok=False)
        with np.load(file) as z:
            assert z["roster"].tolist() == seal["roster"]
            x, j, ids, e, a, c, b, h = [
                t.tensor(z[k])
                for k in ["x", "j", "ids", "edge", "a", "call", "pre", "hist"]
            ]
        assert ids.tolist() == seal["mask"]
        evaluate(x, j, "I", (e, a, c, ids, b, h))
