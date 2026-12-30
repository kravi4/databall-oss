"""One-shot paired evaluation after all ordinary predictions are frozen."""

from compare32 import *
from results32 import failure, estimate


def pick(y, s):
    return np.take_along_axis(y, s[:, None, :, None], 2)


def metrics():
    for name in ("predictions", "outputs"):
        lock = json.load(open("evidence/" + name + ".json"))
        assert len(lock) == 40 and all(sha(R / k) == v for k, v in lock.items())
    g = np.load(R / "groups.npz")
    ids = g["ids"]
    x = np.load(R / "T.npy", mmap_mode="r")
    y = x[:, grid + 50, :10]
    truth = pick(y, ids)
    assert truth.shape == (1200, 40, 2, 2)
    p = defaultdict(list)
    dr = defaultdict(list)
    vis = []
    bank = []
    prob = []
    decision = []
    radius = []
    for i in range(0, 1200, 30):
        s = ids[i : i + 30]
        z = np.load(R / f"out{i}.npz")
        n = np.load(R / f"new{i}.npz")
        b = np.load(R / f"priv{i}.npz")
        h, v, uv = diagnostic(R, i)
        vis.append(np.take_along_axis(v, s[:, None, :], 2))
        for k in ["BCDEF", "C", "BCEF", "F"]:
            p[k].append(pick(z[k], s))
        for k in (
            "Direct",
            "Rank",
            "Selective",
            "Interior",
            "Boundary",
            "Ungated",
            "Local",
            "Full",
            "Causal",
        ):
            p[k].append(pick(n[k], s))
        for k in ("OracleID", "OracleBoth", "OracleAll"):
            p[k].append(pick(b[k], s))
        p["Center"].append(np.broadcast_to([70.5, 25], (30, 40, 2, 2)))
        bank.append(np.stack([pick(a, s) for a in z["bank"]]))
        prob.append(np.take_along_axis(n["prob"], s[..., None], 1))
        decision.append(np.take_along_axis(n["selected"], s, 1))
        radius.append(pick(n["radius"][..., None], s)[..., 0])
        raw = np.stack([np.load(R / f"geo{j}.npz")["h"] for j in range(i, i + 30)])
        for k, a in [("F", z["camF"]), ("C", z["camR"]), ("Causal", old.smooth(raw))]:
            dr[k].append(
                norm(geo.project(a, uv) - x[i : i + 30, times + 50, :10]).max(2)
            )
    p = {k: np.concatenate(q) for k, q in p.items()}
    assert all(q.shape == truth.shape and np.isfinite(q).all() for q in p.values())
    d = {k: np.concatenate(q) for k, q in dr.items()}
    np.savez(R / "panel.npz", **p)
    np.savez(R / "drift.npz", **d)
    v = np.concatenate(vis)
    length = failure((~v).transpose(0, 2, 1).reshape(-1, 201)).reshape(-1, 2)
    gap = length.max(1) >= 25
    assert gap.any()
    groups = dict(
        initial=~v[:, 0].all(1),
        crossing=norm(truth[:, :, 0] - truth[:, :, 1]).min(1) < 4,
        rotation=g["call"] == 3,
        short=length.max(1) < 12,
        medium=(length.max(1) >= 12) & ~gap,
        long=gap,
        double=(~v).all(2).any(1),
        bothlong=failure((~v).all(2)) >= 25,
    )
    np.savez(R / "strata", **groups)
    ix = np.random.default_rng(41).integers(0, 1200, (5000, 1200), dtype="i")
    count = gap[ix].sum(1)
    assert count.min() > 0
    adj = lambda v: np.percentile(v, [2.5 / 6, 100 - 2.5 / 6], axis=0)
    ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0)
    report = {}
    wins = {}
    peaks = {}
    draws = {}
    for tag, a in p.items():
        err = norm(a - truth)
        peak = peaks[tag] = err.max((1, 2))
        win = wins[tag] = peak <= 5
        camera = (
            None
            if tag in ("OracleBoth", "OracleAll", "Center")
            else (tag if tag in ("C", "Causal") else "F")
        )
        vals, draw = estimate(
            err, d[camera] > 3 if camera else np.zeros((1200, 201), bool), ix
        )
        vals = np.r_[vals, 100 * win[gap].mean()]
        draw = np.c_[draw, 100 * (win & gap)[ix].sum(1) / count]
        draws[tag] = draw
        if tag == "BCDEF":
            ref = draw
            control = win
            before = vals
        near = norm(a[:, :, :, None] - y[:, :, None])
        near = np.where(ids[:, None, :, None] // 5 == slots // 5, near, np.inf)
        valid = near.min(3) <= 5
        switches = (
            (np.diff(near.argmin(3), axis=1) != 0) & valid[:, 1:] & valid[:, :-1]
        ).sum()
        first = np.bincount((err > 5).any(2).argmax(1)[~win] // 5, minlength=8)
        check = [
            vals[0] > 65,
            vals[3] > 98.5,
            vals[4] < 1.5,
            vals[5] > 50,
            camera is not None and vals[1] < 1,
            vals[2] < 12,
        ]
        report[tag] = dict(
            whole=vals[0],
            named=vals[3],
            rmse=vals[4],
            tail=vals[2],
            long=vals[5],
            camera=camera,
            drift=vals[1] if camera else None,
            success=win.sum(),
            switches=switches,
            first=first,
            groups={k: 100 * win[j].mean() for k, j in groups.items() if j.any()},
            repair=(win & ~control).sum(),
            damage=(~win & control).sum(),
            extreme=(peak > 20).sum(),
            ci=ci(draw),
            delta_ci=ci(draw - ref),
            adjusted=adj(draw),
            adjusted_delta=adj(draw - ref),
            signed=vals - before,
            relative=1 - vals / before,
            checks=check,
            met=all(check),
        )
        if not camera:
            for key in ["ci", "delta_ci", "adjusted", "adjusted_delta"]:
                report[tag][key] = report[tag][key].tolist()
                for row in report[tag][key]:
                    row[1] = None
            for key in ["signed", "relative"]:
                report[tag][key] = report[tag][key].tolist()
                report[tag][key][1] = None
        print(tag, vals, flush=True)
    write("results", report)
    err = norm(p["Full"] - truth)
    b = np.concatenate(bank, 1)
    e = norm(b - truth)
    best = e.max((2, 3)).min(0)
    pro = np.concatenate(prob)
    sel = np.concatenate(decision)
    available = best <= 5
    rad = np.concatenate(radius)
    yhat = np.take_along_axis(pro, sel[..., None], 2)[..., 0]
    actual = norm(p["Selective"] - truth).max(1) <= 5
    changed = sel != 1
    ece = (
        sum(
            abs((yhat - actual)[np.minimum(9, (10 * yhat).astype(int)) == j].sum())
            for j in range(10)
        )
        / actual.size
    )
    full = wins["Full"]
    q = wins["Direct"]
    assert np.array_equal(
        np.take_along_axis(b, sel[None, :, None, :, None], 0)[0], p["Selective"]
    )
    compare = {}
    for k in p:
        compare[k] = dict(
            gain=(full & ~wins[k]).sum(),
            loss=(~full & wins[k]).sum(),
            delta=ci(draws["Full"] - draws[k])[:, [0, 3, 4, 5]],
        )
    write("comparisons", compare)
    write(
        "audit",
        dict(
            groups={k: v.sum() for k, v in groups.items()},
            bank=7,
            oracle=available.sum(),
            pointRecall=(e <= 5).any(0).mean(),
            diversity=np.mean(
                [norm(a - c).mean() for j, a in enumerate(b) for c in b[:j]]
            ),
            regret={
                k: (peaks[k] - best).mean()
                for k in ("BCDEF", "Direct", "Rank", "Selective", "Full")
            },
            missed=(available & ~full).sum(),
            beyond=(full & ~available).sum(),
            named_oracle=(e.max(2).min(0) <= 5).all(1).sum(),
            availableLosses=(available & ~control).sum(),
            extracted=(available & ~control & full).sum(),
            changed=changed.sum(),
            risk=float((~actual[changed]).mean()) if changed.any() else None,
            calibration=ece,
            brier=((yhat - actual) ** 2).mean(),
            corrections=(wins["Selective"] & ~q).sum(),
            damage=(q & ~wins["Selective"]).sum(),
            uncertainty={
                k: [
                    int(j.sum()),
                    float((err[j] <= rad[j]).mean()),
                    float(2 * rad[j].mean()),
                ]
                for k, j in dict(all=np.ones(len(v), bool), **groups).items()
                if j.any()
            },
        ),
    )


if __name__ == "__main__":
    metrics()
