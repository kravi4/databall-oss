from model25 import *
import sys, subprocess

sys.path.insert(0, "../sprint24")
from metrics24 import *
from recover24 import bridge

Z = Path(os.environ["Z"])


def pair(x, s):
    return np.take_along_axis(x, s[:, None, :, None], 2)


def run(z, o, elapsed, final):
    b = z["initial"][:, :10]
    s = z["ids"][:, :2]
    n = len(o)
    r = np.arange(n)[:, None]
    rot = z["call"] == 3
    truth = pair(z["x"], s)
    init = pair(b[:, None], s)[:, 0].astype(float)
    common = np.tile(ticks % 5 != 0, (n, 1))
    pred = {}
    record = {}
    out = {}
    diag = {}

    def add(key, p, start=None, frames=0):
        assert np.isfinite(p).all()
        pred[key] = p.astype("f")
        record[key] = rows(p, truth, common)
        out[key] = dict(
            metrics=stats(record[key], rot),
            frames=frames,
            sec=time.process_time() - start if start else 0,
        )

    for m in (8, 16):
        times = uniform(n, m)
        fix = truth[r, times - 1]
        for name, v in [
            ("oracle", fix),
            ("noise", fix + np.random.default_rng(27 + m).normal(size=fix.shape)),
            (
                "swap",
                np.where(
                    np.random.default_rng(41 + m).random((n, m, 1, 1)) < 0.1,
                    fix[:, :, ::-1],
                    fix,
                ),
            ),
        ]:
            add(name + str(m), bridge(init, times, v))
    q = z["visible"][:, 4::5, :10]
    valid = np.take_along_axis(q, s[:, None], 2).all(2)
    add(
        "camera",
        pair(
            recover(
                b, np.where(valid[:, :, None, None], z["x"][:, 4::5, :10], np.nan), None
            ),
            s,
        ),
    )
    empty = np.full((n, 16, 10, 2), np.nan)
    add("world", pair(recover(b, empty, np.zeros(empty.shape[:-1]), 80, True), s))
    for mode in ("raw", "forward", "full"):
        start = time.process_time()
        x, c, post = track(o, b, mode)
        trackcost = time.process_time() - start

        def arm(key, hy=True, sync=False, lag=80, defense=True):
            vis = pair(x, s)
            ok = np.isfinite(vis[..., 0])
            v = np.where(ok.all(2)[:, :, None, None], x, np.nan) if sync else x
            add(
                key,
                pair(recover(b, v, c, lag, hy, defense), s),
                time.process_time() - trackcost,
                16,
            )

        arm(mode + "Linear", False)
        arm(mode)
        if mode == "raw":
            arm("syncRaw", False, True)
        if mode == "forward":
            arm("live", lag=0)
            arm("lag5", lag=5)
        if mode == "full":
            arm("sync", False, True)
            arm("noDefense", defense=False)
            arm("syncHybrid", True, True)
            nr = o.copy()
            nr[:, 0] = np.nan
            begin = time.process_time()
            nx, nc, _ = track(nr, b)
            add("noReference", pair(recover(b, nx, nc, 80, True), s), begin, 16)
        distances = norm(x[:, :, :, None] - z["x"][:, 4::5, None, :10])
        who = distances.argmin(-1)
        seen = np.isfinite(x[..., 0])
        ok = (who == np.arange(10)) & (distances.min(-1) < 2)
        change = (who[:, 1:] != who[:, :-1]) & seen[:, 1:] & seen[:, :-1]
        mask = np.isfinite(pair(x, s)[..., 0])
        idx = np.arange(1, 17)[None, :, None]
        gaps = (
            np.diff(
                np.maximum.accumulate(
                    np.concatenate(
                        [np.zeros((n, 1, 2)), idx * mask, np.full((n, 1, 2), 16)], 1
                    ),
                    1,
                ),
                axis=1,
            ).max(1)
            / 2
        )
        last = np.maximum.accumulate(idx * mask, 1)
        recoveries = mask[:, 1:] & ~mask[:, :-1]
        latency = ((idx[:, :, 0][:, 1:, None] - last[:, :-1]) / 2)[recoveries]
        diag[mode] = dict(
            hz=mask.mean() * 2,
            paired=mask.all(2).mean() * 2,
            medianGap=np.median(gaps),
            p95=np.percentile(gaps, 95),
            maximum=gaps.max(),
            correct=ok[seen].mean(),
            switch=int(change.sum()),
            fragment=int((recoveries & (last[:, :-1] > 0)).sum()),
            reacquire=latency.mean(),
            missing=int((~mask.any(1)).sum()),
        )
        if final and mode == "full":
            np.savez(
                D / "observations.npz",
                raw=o,
                post=post,
                timestamp=[-4.4, 0, *np.arange(0.5, 8.1, 0.5)],
                xy=x,
                visible=seen,
                variance=np.where(seen, 0.05 + 2 * (1 - c) ** 2, np.inf),
                hz=mask.mean(1) * 2,
                gaps=gaps,
            )
    for m in (8, 12):
        for kind in ("uniform", "random", "learned"):
            for seed in (17, 27, 41):
                start = time.process_time()
                sel = schedule(o, m, kind, seed)
                x, c, _ = track(np.where(sel[..., None, None], o, np.nan), b)
                key = kind + str(m) + "s" + str(seed)
                add(key, pair(recover(b, x, c, 80, True), s), start, m)
                if final:
                    np.save(D / (key + ".npy"), sel)
                if kind == "uniform":
                    break
    for k, v in out.items():
        if v["frames"]:
            cost = v["sec"] + elapsed * (v["frames"] + 2) / 18
            v.update(
                cpu=cost,
                hitsPerSecond=v["metrics"][0] * n / cost,
                hitsPerFrame=v["metrics"][0] / (v["frames"] + 2),
            )
    W = np.random.default_rng(41).multinomial(n, np.full(n, 1 / n), size=5000)
    ci = {
        k: np.percentile(W @ (record["full"][:, 2] - v[:, 2]) / n, [1.25, 98.75])
        for k, v in record.items()
    }
    summary = dict(
        arms=out, delta=ci, diag=diag, rotation=int(rot.sum()), detector=elapsed
    )
    if final:
        np.savez(D / "rows.npz", **record)
        np.savez(D / "pred.npz", **pred)
        Path("evidence/results.json").write_text(
            json.dumps(summary, default=lambda a: a.tolist(), indent=1)
        )
    print(diag, out["full"])


def checks(o, b):
    a = o.copy()
    a[:, 10:] = np.nan
    for lag in [0, 5]:

        def f(u):
            x, c, _ = track(u, b, "forward")
            return recover(b, x, c, lag, True)

        assert np.array_equal(f(o)[:, : 44 - lag], f(a)[:, : 44 - lag])
    for seed in (17, 27, 41):
        keep = schedule(o, 8, "learned", seed)
        assert np.array_equal(
            keep,
            schedule(np.where(keep[..., None, None], o, np.nan), 8, "learned", seed),
        )
    print("causal lag and skipped-frame invariants passed")


def replay():
    z = np.load(Z / "L.npz")
    s = z["ids"][:, :2]
    a = pair(z["x"], s).astype(float)
    b = pair(z["initial"][:, None], s)[:, 0].astype(float)
    n = len(a)
    tt = uniform(n, 8)
    fix = a[np.arange(n)[:, None], tt - 1]
    dict24 = {}
    for tag, val in [
        ("u8", fix),
        ("noise8", fix + np.random.default_rng(35).normal(size=fix.shape)),
        (
            "swap8",
            np.where(
                np.random.default_rng(49).random((n, 8, 1, 1)) < 0.1,
                fix[:, :, ::-1],
                fix,
            ),
        ),
        ("camera", None),
    ]:
        if val is None:
            vis = np.take_along_axis(z["visible"], s[:, None], 2).all(2)
            hidden = ~(vis & (ticks % 5 == 0))
            p = recover(
                b, np.where(hidden[:, 4::5, None, None], np.nan, a[:, 4::5]), None
            )
        else:
            p = bridge(b, tt, val)
            hidden = np.tile(ticks % 10 != 0, (n, 1))
        v = rows(p, a, hidden)
        assert np.array_equal(v[:, :3], np.load(Z / "rows.npz")[tag][0, :, :3]), tag
        dict24[tag] = v[:, 2].mean()
    print(dict24)


if __name__ == "__main__":
    replay()
    if sys.argv[1] == "final":
        for name in ("design", "lock"):
            subprocess.run(
                ["shasum", "-a", "256", "-c", "evidence/" + name + ".sha256"],
                check=True,
            )
        seal = json.loads(Path("evidence/seal.json").read_text())
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha(D / "M.npz") == seal["sha"] and all(
            sha(D / k) == v for k, v in seal["frames"].items()
        )
        (D / "opened").touch(exist_ok=False)
        start = time.process_time()
        o = extract([records(D / f"m{i}.bin") for i in range(1200)])
        elapsed = time.process_time() - start
        np.save(D / "pixels.npy", o)
        run(dict(np.load(D / "M.npz")), o, elapsed, True)
    else:
        z = {k: v[:32].copy() for k, v in np.load(Z / "L.npz").items()}
        flip = z["initial"][:, 10, 0] < 47
        for k in ["initial", "x"]:
            z[k][flip, ..., 0] = 94 - z[k][flip, ..., 0]
        o = np.load(D / "dev.npy")[:32]
        checks(o, z["initial"][:, :10])
        run(z, o, 1, False)
