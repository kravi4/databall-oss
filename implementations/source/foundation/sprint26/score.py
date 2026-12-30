from bench import *


def evaluate():
    for name in ("design", "pixel", "lock"):
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/" + name + ".sha256"], check=True
        )
    for k, h in json.load(open("evidence/seal.json")).items():
        assert sha(D / k) == h
    (D / "opened").touch(exist_ok=False)
    nets = loadnets(False)
    T = np.load(D / "N.npy", mmap_mode="r")
    b = T[:, 0].copy()
    meta = np.load(D / "group.npz")
    s = meta["ids"]
    rot = meta["call"] == 3
    truth = pair(T[:, grid], s)
    n = len(s)
    pred = {}
    v = {}
    statsall = {}
    diag = {}
    pixel = {}

    def add(key, p, cpu, var=None):
        y = pair(p, s)
        assert np.isfinite(y).all()
        pred[key] = y.astype("f")
        v[key] = rows(y, truth, np.ones((n, 40), bool))
        e = norm(y - truth)
        a = dict(
            metrics=stats(v[key], rot),
            cost=cpu,
            tail=np.percentile(e, 95),
            markerFree=v[key][::6, 2].mean(),
            crossing=int(
                v[key][norm(truth[:, :, 0] - truth[:, :, 1]).min(1) < 3, 2].sum()
            ),
        )
        if var is not None:
            sigma = pair(var, s) ** 0.5
            a.update(
                coverage=(abs(y - truth) < 1.645 * sigma).mean(),
                width=3.29 * sigma.mean(),
            )
        statsall[key] = a
        print(key, a["metrics"], flush=True)
        np.save(D / (key + "-pred.npy"), pred[key])

    start = time.process_time()
    p = frozen(n, b)
    add("XXV", p, time.process_time() - start)
    costs = np.load(D / "cost.npy")
    data = np.stack([np.load(D / f"p{i}.npy") for i in range(n)])
    for hz in [2, 5, 10, 25]:
        ind = np.where(times % (50 // hz) == 0)[0]
        ts = times[ind]
        o = data[:, ind]
        key = "rate" + str(hz)
        cost = costs[:, ind, 0].sum() + (costs[:, ind, 1].sum() if hz == 25 else 0)
        total = err = hits = 0
        for j, tick in enumerate(ts[1:], 1):
            a = o[:, j]
            dist = norm(a[:, :, None, 11:13] - T[:, tick, None, :10])
            ok = np.isfinite(a[:, :, 0])
            matched = np.where(ok[..., None], dist, np.inf).min(1)
            hits += (matched < 2).sum()
            total += ok.sum()
            err += np.nansum(dist.min(2))
        pixel[key] = dict(
            cpu=cost,
            recall=hits / (n * 10 * (len(ts) - 1)),
            error=err / total,
            detections=int(total),
        )
        start = time.process_time()
        x, c = track(o, b, ts)
        part = cost + time.process_time() - start
        diag[key] = diagnostic(x, ts, b, T, s, c)

        def arm(name, y, steps, neural=True, lag=500, shuffle=False, base=part):
            now = time.process_time()
            corrected = refine(y, ts, steps) if steps else y
            p, var = decode(corrected, ts, nets if neural else [], lag, shuffle)
            add(name, p, base + time.process_time() - now, var)

        arm(key, x, 3)
        if hz != 25:
            continue
        np.save(D / "tracks.npy", x)
        arm("linear", x, 0, False)
        arm("camera", x, 3, False)
        arm("independent", x, 0)
        arm("alternate", x, 1)
        arm("live", x, 0, False, 0)
        arm("lag", x, 0, False, 25)
        arm("shuffle", x, 3, shuffle=True)
        for mode in ["raw", "noflow"]:
            st = time.process_time()
            a, conf = track(o, b, ts, mode)
            base = cost - costs[:, ind, 1].sum() + time.process_time() - st
            diag[mode] = diagnostic(a, ts, b, T, s, conf)
            arm(mode, a, 3, base=base)
            if mode == "raw":
                arm("jersey", a, 0, False, base=base)
        # equal 40 additional images, no unpurchased optical flow inputs
        for kind in ["uniform", "deadline", "random", "learned"]:
            for seed in seeds if kind == "random" else [17]:
                name = kind + str(seed)
                st = time.process_time()
                sel = schedule(o, kind, 40, seed)
                obs = np.where(sel[:, :, None, None], o, np.nan)
                obs[..., 16:] = np.nan
                y, _ = track(obs, b, ts)
                base = costs[:, ind, 0][sel].sum() + time.process_time() - st
                arm(name, y, 3, base=base)
                np.save(D / (name + ".npy"), sel)
                diag[name] = diagnostic(y, ts, b, T, s, c)
    W = np.random.default_rng(41).multinomial(n, np.ones(n) / n, 5000)
    main = v["rate25"]
    ci = {}
    for k, a in v.items():
        ci[k] = np.percentile(W @ (main[:, 2] - a[:, 2]) / n, [2.5, 97.5])
        statsall[k].update(
            repaired=int(((main[:, 2] == 1) & (a[:, 2] == 0)).sum()),
            damaged=int(((main[:, 2] == 0) & (a[:, 2] == 1)).sum()),
        )
        if k.startswith("rate"):
            boot = W @ a / n
            statsall[k]["interval"] = np.percentile(
                np.c_[boot[:, 2], boot[:, 1] / 80, np.sqrt(boot[:, 3] / 80)],
                [2.5, 97.5],
                axis=0,
            )
    cross = norm(truth[:, :, 0] - truth[:, :, 1]).min(1) < 3
    output = dict(
        arms=statsall,
        delta=ci,
        diag=diag,
        pixel=pixel,
        rotations=int(rot.sum()),
        crossings=int(cross.sum()),
        count=int(main[:, 2].sum()),
    )
    np.savez(D / "rows.npz", **v)
    Path("evidence/results.json").write_text(
        json.dumps(output, default=lambda a: a.tolist(), allow_nan=False, indent=1)
    )


if __name__ == "__main__":
    evaluate()
