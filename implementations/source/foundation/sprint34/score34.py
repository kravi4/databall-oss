"""One-shot paired evaluation after all ordinary predictions are frozen."""

from compare32 import *
from results32 import failure, estimate


def pick(y, s):
    return np.take_along_axis(y, s[:, None, :, None], 2)


def metrics():
    for name in ("predictions", "outputs", "u_forecasts"):
        lock = json.load(open("evidence/" + name + ".json"))
        assert len(lock) == 40 and all(sha(R / k) == v for k, v in lock.items())
    g = np.load(R / "groups.npz")
    ids = g["ids"]
    x = np.load(R / "U.npy", mmap_mode="r")
    y = x[:, grid + 50, :10]
    truth = pick(y, ids)
    assert truth.shape == (1200, 40, 2, 2)
    p = defaultdict(list)
    dr = defaultdict(list)
    landmark = defaultdict(list)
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
        # Independent geometric check using held-out projections at 12 arc landmarks.
        theta = np.arange(12) * np.pi / 6
        pts = np.stack([75 + 6 * np.cos(theta), 25 + 6 * np.sin(theta)], -1)
        q = np.c_[pts, np.ones(len(pts))] @ h[..., :9].reshape(30, 201, 3, 3).swapaxes(
            -1, -2
        )
        center = np.array([240, 144])
        delta = q[..., :2] / q[..., 2:] - center
        projected = center + delta * (
            1 + h[..., 9, None, None] * (delta**2).sum(-1, keepdims=True) / 240**2
        )
        vis.append(np.take_along_axis(v, s[:, None, :], 2))
        m = np.load(R / f"u{i}.npz")
        p["Sprint33"].append(pick(n["Full"], s))
        p["Causal"].append(pick(n["Causal"], s))
        for k in "Local B C BC D E BD CD BCD BCE BDE CDE Full".split():
            p[k].append(pick(m[k], s))
        prob.append(m["cuts"])
        decision.append(m["changed"])
        radius.append(
            np.stack(
                [
                    pick(a[..., None], s)[..., 0]
                    for a in [n["radius"], m["uncalibrated"], m["radius"], m["group"]]
                ]
            )
        )
        bank.append(np.stack([pick(a, s) for a in m["options"]]))
        for k in ("OracleID", "OracleBoth", "OracleAll"):
            p[k].append(pick(b[k], s))
        p["Center"].append(np.broadcast_to([70.5, 25], (30, 40, 2, 2)))
        raw = np.stack([np.load(R / f"geo{j}.npz")["h"] for j in range(i, i + 30)])
        for k, a in [
            ("F", z["camF"]),
            ("B", m["camB"]),
            ("C", m["camC"]),
            ("BC", m["camBC"]),
            ("Causal", old.smooth(raw)),
        ]:
            landmark[k].append(norm(geo.project(a, projected) - pts))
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
            else (
                "Causal"
                if tag == "Causal"
                else "BC" if tag == "Full" else "".join(j for j in "BC" if j in tag) or "F"
            )
        )
        vals, draw = estimate(
            err, d[camera] > 3 if camera else np.zeros((1200, 201), bool), ix
        )
        vals = np.r_[vals, 100 * win[gap].mean()]
        draw = np.c_[draw, 100 * (win & gap)[ix].sum(1) / count]
        draws[tag] = draw
        if tag == "Sprint33":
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
            vals[0] > 80,
            vals[3] > 99,
            vals[4] < 1.25,
            vals[5] > 75,
            camera is not None and vals[1] < 1,
            vals[2] < 10,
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
    full = wins["Full"]
    compare = {}
    for k in p:
        compare[k] = dict(
            gain=(full & ~wins[k]).sum(),
            loss=(~full & wins[k]).sum(),
            delta=ci(draws["Full"] - draws[k])[:, [0, 3, 4, 5]],
        )
    write("comparisons", compare)
    from scene import streams

    cuts = np.concatenate(prob)
    at = np.ceil((5 + np.array(streams[1][:1200]) % 7) * 25 / 2).astype(int)
    # Only in-window events are eligible
    available = at < 201
    hit = (cuts & (abs(np.arange(201) - at[:, None]) <= 4)).any(1) & available
    camera = {}
    for k, z in d.items():
        ok = (z <= 1) & (np.arange(201) >= at[:, None])
        dur = (ok.argmax(1) - at)[ok.any(1)]
        camera[k] = dict(
            arc_median95=np.percentile(np.concatenate(landmark[k]), [50, 95]),
            opening=(z[:, :13] > 3).sum(),
            ever=(z.max(1) > 3).sum(),
            median95_frames=np.percentile(dur, [50, 95]),
            censored=(available & ~ok.any(1)).sum(),
        )
    oldr, rawr, rad, grp = np.concatenate(radius, axis=1)
    masks = dict(
        all=np.ones_like(err, bool),
        **{
            k: np.broadcast_to(j[:, None, None], err.shape)
            for k, j in groups.items()
            if j.any()
        },
    )
    masks.update({str(i): grp == i for i in range(4) if (grp == i).any()})

    def table(errors, r):
        return {
            k: [
                j.sum(),
                (errors[j] <= r[j]).mean(),
                2 * r[j].mean(),
                np.maximum(0.9 * (errors[j] - r[j]), 0.1 * (r[j] - errors[j])).mean(),
            ]
            for k, j in masks.items()
        }

    write(
        "audit",
        dict(
            groups={k: v.sum() for k, v in groups.items()},
            uncertainty=table(err, rad),
            raw=table(err, rawr),
            prior=table(norm(p["Sprint33"] - truth), oldr),
            oracle=(best <= 5).sum(),
            missed=((best <= 5) & ~full).sum(),
            beyond=((best > 5) & full).sum(),
            regret=(peaks["Full"] - best).mean(),
            positive=np.maximum(0, peaks["Full"] - best).mean(),
            changed=np.concatenate(decision).sum(),
            camera=camera,
            events=available.sum(),
            hit=hit.sum(),
            false=cuts.sum() - hit.sum(),
            boundary={
                k: [
                    (peaks[k] > 5).sum(),
                    (norm(p[k] - truth)[:, j] > 5).any((1, 2)).sum(),
                ]
                for k in ["Full", "Sprint33"]
                for j in [np.r_[0:5, 35:40]]
            },
        ),
    )


if __name__ == "__main__":
    metrics()
