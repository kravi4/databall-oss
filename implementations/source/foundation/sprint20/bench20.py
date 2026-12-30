from joint20 import *
from bench19 import gaps19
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
    np.savez_compressed(M / "latent.npz", prob=P, activity=A, weights=w)
    return result


@t.no_grad()
def evaluate(x, j, name, labels=None):
    y, m = observed(x, j, 0)
    start = time.monotonic()
    if labels is None:
        with np.load(L / f"{name}pred.npz") as z:
            prior, old = [t.tensor(z[k]) for k in ("prior", "all")]
    else:
        prior, old = controls(y, j)
    split = time.monotonic()
    preds, P, A, w = predict(y, j, prior, old)
    preds.update(prior=prior, old=old)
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
        edge, a, call, ids = labels
        info["match"] = diagnostics(P, A, w, edge, a, call, scores)
        info["gaps"] = joint20(x, ids, preds["all"])
        info["baseline"] = gaps19(x, j)
    save(name, info)
    np.savez(M / f"{name}pred.npz", **preds)
    np.savez(M / f"{name}rows.npz", **scores)
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        M / f"vis{name}.npz",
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
        x, j, a, e = exposed()
        ids = j[:, None] // 5 * 5 + (j[:, None] + t.arange(5)) % 5
        evaluate(
            x[:36],
            j[:36],
            "smoke",
            (e[:36], a[:36], a[:36].clamp_max(4).amax(1), ids[:36]),
        )
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        audit = json.loads(Path("evidence/audit.json").read_text())
        assert audit["maximum"] < 0.001 and audit["count"] >= 1000
        file = M / "H.npz"
        seal = json.loads(Path("evidence/seal.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (M / "opened").touch(exist_ok=False)
        with np.load(file) as z:
            x, j, ids, e, a, c = [
                t.tensor(z[k]) for k in ["x", "j", "ids", "edge", "a", "call"]
            ]
        assert ids.tolist() == seal["mask"]
        evaluate(x, j, "H", (e, a, c, ids))
