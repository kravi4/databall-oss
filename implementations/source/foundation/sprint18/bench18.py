from filter18 import *
import subprocess


def diagnostics(err, a, l, edge, j, truth, stuff):
    e, b, paths, wt, ess, alive, cost = stuff
    pred = e[:, :, :6].argmax(2)
    cm = t.bincount((a * 6 + pred).flatten(), minlength=36).reshape(6, 6)
    rec = cm.diag() / cm.sum(1).clamp_min(1)
    f1 = 2 * cm.diag() / (cm.sum(1) + cm.sum(0)).clamp_min(1)
    mask = j >= 5
    acc = (
        b.argmax(2)
        == edge.gather(2, (j % 5)[:, None, None].expand(-1, 40, 1)).squeeze(2)
    )[mask]

    def first(b):
        return t.where(b, t.arange(b.size(1)), 40).amin(1)

    onset = first(a > 0)
    h = e[:, :-2, 7].sigmoid()
    patherr = (paths - truth[:, None]).norm(dim=-1)
    prob = (wt[:, :, None] * (patherr <= 5)).sum(1)
    out = dict(
        confusion=cm,
        recall=rec,
        macro=f1.mean(),
        classes=int((cm.sum(0) > 0).sum()),
        accuracy=(a == pred).float().mean(),
        majority=cm.sum(1).max() / a.numel(),
        matchup=acc.float().mean(),
        delayMAE=(l - e[:, :, 6]).abs()[l > 0].mean() / 5,
        onsetMAE=(onset - first(pred > 0)).abs().float().mean() / 5,
        ESS=ess.mean(),
        survivors=alive[:, -1].float().mean(),
        particleSeconds=cost,
        oracleRMSE=patherr.square().mean(2).min(1).values.mean().sqrt(),
        spread=(paths.std(1).mean()),
        resamples=(ess < 13.2).sum(),
    )
    arr = dict(
        event=a, classified=pred, alert=h, ess=ess, alive=alive, paths=paths, weights=wt
    )
    for key, d in err.items():
        bad = d > 5
        fail = first(bad)
        valid = fail < 40
        cp = first(d.diff(dim=1, prepend=d[:, :1]) > 1.0)
        back = first((~bad) & (t.arange(40) > fail[:, None]))
        cause = a[t.arange(len(a)), fail.clamp_max(39)]
        target = bad[:, 2:]
        alarm = h > 0.5
        both = (target & alarm).sum()
        lead = fail - first(alarm)
        called = valid & alarm.any(1)
        out[key] = dict(
            precision=both / alarm.sum().clamp_min(1),
            recall=both / target.sum().clamp_min(1),
            nAlerts=alarm.sum(),
            brier=(h - target.float()).square().mean(),
            meanLead=(lead[called].float().mean() / 5 if called.any() else None),
            pairedCalls=called.sum(),
            nFailed=valid.sum(),
            firstByClass=t.bincount(cause[valid], minlength=6),
            firstSeconds=fail[valid].float().mean() / 5,
            recoveryCensored=(back - fail)[valid].float().mean() / 5,
            never=((back == 40) & valid).sum(),
            triggerOffset=(fail - onset)[valid].float().mean() / 5,
            changes=(cp < 40).sum(),
        )
        arr[key] = d
        arr[key + "timing"] = t.stack([fail, cp, back, cause], 1)
    out["coverage"] = (
        ((truth >= paths.amin(1)) & (truth <= paths.amax(1))).float().mean()
    )
    np.savez_compressed(K / "timeline.npz", **arr)
    return out


@t.no_grad()
def evaluate(x, j, h, name, labels=None):
    y, m = observed(x, j, 0)
    start = time.monotonic()
    if labels is None:
        with np.load(J / f"{name}pred.npz") as z:
            prior, base = [t.tensor(z[k]) for k in (full, "base")]
    else:
        old = infer(y, j)[0]
        prior, base = old[full], old["base"]
    split = time.monotonic()
    preds, stuff = run(y, j, base)
    preds.update(prior=prior, base=base)
    elapsed = time.monotonic() - split
    assert all(t.isfinite(p).all() for p in preds.values())
    scores = {k: score(v, x, j) for k, v in preds.items()}
    main = scores[full]
    err = (preds[full] - at(x, j)).norm(dim=-1)
    info = dict(
        n=len(j),
        metrics={k: agg(v[None]) for k, v in scores.items()},
        seconds=elapsed,
        controls=split - start,
        strict=int(main[:, 4].sum()),
        sides=[agg(main[i.numpy()][None]) for i in (j < 5, j >= 5)],
    )
    if labels is not None:
        info["diagnostic"] = diagnostics(
            {
                k: (preds[k] - at(x, j)).norm(dim=-1)
                for k in [full, "adaptive", "prior"]
            },
            *labels,
            j,
            at(x, j),
            stuff,
        )
        info["joint"] = multi(x, j, None)
    save(name, info)
    np.savez(K / f"{name}pred.npz", **preds)
    np.savez(K / f"{name}rows.npz", **scores)
    ids = t.tensor([0, err.amax(1).argmax()])

    def scene(k):
        v = x[ids].clone()
        v[t.arange(2), :, j[ids]] = preds[k][ids]
        return v

    np.savez(
        K / f"vis{name}.npz",
        x=x[ids],
        old=scene("prior"),
        new=scene(full),
        obs=y[ids].masked_fill(m[ids, :, :, None], t.nan),
        indices=ids,
    )
    print(name, info["metrics"][full], elapsed, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        x, j, a, l, edge = fixture(40, 1101)
        evaluate(x, j, None, "smoke", (a, l, edge))
    elif mode == "source":
        for name in ["original", "transfer", "zone", "hard", "follow"]:
            evaluate(*read14(name), name)
    elif mode == "final":
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/lock.sha256"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        file = K / "F.npz"
        seal = json.loads(Path("evidence/seal.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == seal["sha"]
        (K / "opened").touch(exist_ok=False)
        with np.load(file) as z:
            x, j, a, l, edge = [
                t.tensor(z[k]) for k in ["x", "j", "a", "delay", "edge"]
            ]
        assert j.tolist() == seal["mask"]
        evaluate(x, j, None, "F", (a, l, edge))
