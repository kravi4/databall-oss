from recover import *
from sim import sha
import time, sys, subprocess
from collections import defaultdict


def process(o, v, old, cost, nets, oracle):
    p = {}
    start = {}
    timing = {}
    dev = {}
    paths = {}
    vis = {}
    for hz in (2, 5, 10, 25):
        ix = (times >= 0) & (times % (50 // hz) == 0)
        ts = times[ix]
        q = o[:, ix]
        cams = v[:, ix]
        before = time.process_time()
        h = stabilize(cams, ts)
        a = map_pixels(q, h)
        init = initialize(a[:, ts <= 50], ts[ts <= 50])
        key = f"rate{hz}"
        start[key] = init
        nodes, conf = evidence(a, ts)
        nodes[:, 0] = init[0]
        z = repair(nodes, ts)
        p[key], var = decode(z, ts, nets)
        timing[key] = time.process_time() - before + cost[:, ix, 0].sum()
        dev[key] = var
        if hz != 25:
            continue
        paths[key] = (z, conf)
        vis[key] = h
        one = initialize(a[:, :1], ts[:1])
        start["single"] = one
        mask = times <= 0
        warm = initialize(
            map_pixels(o[:, mask], stabilize(v[:, mask], times[mask])), times[mask]
        )
        start["preceding"] = warm

        def run(k, u, b, neural=True, clean=True):
            y = u.copy()
            y[:, 0] = b
            if clean:
                y = repair(y, ts)
            p[k] = decode(y, ts, nets if neural else [])[0]

        for k, b in [("single", one[0]), ("preceding", warm[0]), ("oracle", oracle)]:
            run(k, nodes, b)
        run("linear", nodes, init[0], False)
        run("noRepair", nodes, init[0], True, False)
        run("noFlow", evidence(a, ts, False)[0], init[0])
        run("noAppearance", evidence(a, ts, True, False)[0], init[0])
        ind = map_pixels(q, cams)
        run(
            "noTemporalCamera",
            evidence(ind, ts)[0],
            initialize(ind[:, ts <= 50], ts[ts <= 50])[0],
        )
        causal = map_pixels(q, stabilize(cams, ts, "forward"))
        b = initialize(causal[:, :1], ts[:1])[0]
        cpath, _ = track(causal, b, ts)
        for k, lag in [("live", 0), ("lag", 25)]:
            p[k] = decode(cpath, ts, [], lag)[0]
        # retained Sprint 26 forward association with new measurements
        forward, _ = track(a, init[0], ts)
        p["frontOnly"] = decode(refine(forward, ts, 3), ts, nets)[0]
        run("jersey", track(a, init[0], ts, "raw")[0], init[0], False, False)
        before = time.process_time()
        b0 = initialize(old[:, ts <= 50], ts[ts <= 50], True)
        start["XXVI"] = b0
        path, c = track(old, b0[0], ts)
        paths["XXVI"] = (path, c)
        p["XXVI"] = decode(refine(path, ts, 3), ts, nets)[0]
        timing["XXVI"] = time.process_time() - before + cost[:, ix, 1].sum()
        p["XXVIoracle"] = decode(refine(track(old, oracle, ts)[0], ts, 3), ts, nets)[0]
        run("identityOnly", evidence(old, ts)[0], b0[0])
    return p, start, timing, dev, paths, vis


def evaluate():
    for tag in ["design", "pixel", "lock"]:
        subprocess.run(
            ["shasum", "-a", "256", "-c", f"evidence/{tag}.sha256"], check=True
        )
    for name, value in json.load(open("evidence/seal.json")).items():
        assert sha(D / name) == value
    (D / "opened").touch(exist_ok=False)
    nets = loadnets(False)
    T = np.load(D / "O.npy", mmap_mode="r")[:, 50:]
    m = np.load(D / "groups.npz")
    s = m["ids"]
    rot = m["call"] == 3
    ts = np.arange(201) * 2
    truth = pair(T[:, grid], s)
    predictions = defaultdict(list)
    inits = defaultdict(list)
    cpu = defaultdict(float)
    unc = defaultdict(list)
    history = defaultdict(list)
    params = []
    for i in range(0, 1200, 200):
        while not all((D / f"p{j}.npz").exists() for j in range(i, i + 200)):
            time.sleep(3)
        time.sleep(1)
        batch = [dict(np.load(D / f"p{j}.npz")) for j in range(i, i + 200)]
        sl = slice(i, i + 200)
        a, v, old, cost = [
            np.stack([q[k] for q in batch]) for k in ["a", "v", "old", "cost"]
        ]
        del batch
        p, initial, seconds, dev, paths, vis = process(
            a, v, old, cost, nets, T[sl, 0].copy()
        )
        for k, val in p.items():
            assert np.isfinite(val).all(), k
            predictions[k].append(pair(val, s[sl]))
        for k, val in initial.items():
            inits[k].append(val)
        for k, val in seconds.items():
            cpu[k] += val
        for k, val in dev.items():
            unc[k].append(pair(val, s[sl]))
        for k, (x, c) in paths.items():
            history[k].append((pair(x, s[sl]), pair(c[..., None], s[sl])[..., 0]))
        params.append(vis["rate25"])
        print(i + 200, "inferred", flush=True)
    out = {}
    rec = {}
    initstats = {}
    diag = {}
    for k, arr in predictions.items():
        p = np.concatenate(arr)
        np.save(D / (k + ".npy"), p)
        r = rows(p, truth, np.ones((1200, 40), bool))
        rec[k] = r
        err = norm(p - truth)
        out[k] = dict(
            metrics=stats(r, rot),
            hits=int(r[:, 2].sum()),
            stress=r[::7, 2].mean(),
            tail=np.percentile(err, 95),
            cost=cpu.get(k),
        )
        if k in unc:
            sigma = np.concatenate(unc[k]) ** 0.5
            out[k].update(
                coverage=(abs(p - truth) < 1.645 * sigma).mean(),
                width=3.29 * sigma.mean(),
            )
    for k, groups in inits.items():
        b, ok, c, t = [np.concatenate(x) for x in zip(*groups)]
        dist = norm(b - T[:, 0])
        hit = dist[:, :10] <= 5
        np.savez(D / f"init{k}.npz", b=b, ok=ok, confidence=c, latency=t)
        initstats[k] = dict(
            seen=ok.mean(),
            hit=hit.mean(),
            rmse=(np.mean(dist[:, :10] ** 2)) ** 0.5,
            ball=np.mean(dist[:, 10]),
            latency=t[ok].mean() if ok.any() else None,
            ambiguous=(ok & (c < 0.9)).mean(),
            brier=np.mean((np.where(ok, c, 0) - hit) ** 2),
        )
    for k, groups in history.items():
        x, c = [np.concatenate(a) for a in zip(*groups)]
        ok = np.isfinite(x[..., 0])
        last = np.maximum.accumulate(ok * ts[None, :, None], 1)
        returns = ok[:, 1:] & ~ok[:, :-1]
        dist = norm(x[:, :, :, None] - T[:, ts, None, :10])
        who = dist.argmin(-1)
        correct = (who == s[:, None]) & (dist.min(-1) < 2)
        change = ok[:, 1:] & ok[:, :-1] & (who[:, 1:] != who[:, :-1])
        diag[k] = dict(
            switches=int(change.sum()),
            fragments=int(returns.sum()),
            return_s=((ts[None, 1:, None] - last[:, :-1]) / 50)[returns].mean(),
            brier=np.mean((c[:, 1:][ok[:, 1:]] - correct[:, 1:][ok[:, 1:]]) ** 2),
            bothMissing=int((~ok).all(2).sum()),
            observed=ok[:, 1:].mean(),
        )
        np.savez(D / f"path{k}.npz", x=x, c=c)
    np.save(D / "camera.npy", np.concatenate(params))
    np.savez(D / "rows.npz", **rec)
    W = np.random.default_rng(41).multinomial(1200, np.ones(1200) / 1200, 5000)
    for k, r in rec.items():
        delta = rec["rate25"][:, 2] - r[:, 2]
        out[k].update(
            ci=np.percentile(W @ delta / 1200, [2.5, 97.5]),
            repair=int((delta == 1).sum()),
            damage=int((delta == -1).sum()),
        )
        if k.startswith("rate"):
            q = W @ r / 1200
            out[k]["interval"] = np.percentile(
                np.c_[q[:, 2], q[:, 1] / 80, (q[:, 3] / 80) ** 0.5], [2.5, 97.5], axis=0
            )
    Path("evidence/results.json").write_text(
        json.dumps(
            dict(arms=out, initial=initstats, identity=diag, rotation=int(rot.sum())),
            default=lambda a: a.tolist(),
            allow_nan=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    evaluate()
