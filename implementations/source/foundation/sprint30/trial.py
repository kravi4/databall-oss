from reconstruct import *
import multiprocessing as mp, subprocess

letters = "ABCDE"
arms = list(
    dict.fromkeys(
        [
            "plain",
            *letters,
            *[letters[:k] for k in range(2, 6)],
            *[letters.replace(c, "") for c in letters],
        ]
    )
)
lags = [0, 200, 500, 1000, 2000]


def infer(raw, v, h, keys=arms, latency=True):
    out = {}
    records = {}
    cache = {}
    t0 = time.process_time()
    camera = smooth(h)
    for key in keys:
        begin = time.process_time()
        flags = key if key != "plain" else ""
        A, B, C, D, E = [c in flags for c in letters]
        if (B, D) not in cache:
            a = observations(raw, v, camera, D)
            p = proposals(a, cues(a) if B else np.nan_to_num(a[..., 3:8]))
            cache[B, D] = (p, viterbi(*p))
        prop, dp = cache[B, D]
        x, w = gather(prop, dp if C else None, 201)
        y, hyp, width = bridge(x, w, 201, A, E)
        out[key] = y.astype("f")
        records[key] = time.process_time() - begin
        if key == letters:
            out.update(
                hyp=hyp.astype("f"), width=width.astype("f"), camera=camera, nodes=x
            )
            if latency:
                for delay in lags:
                    before = time.process_time()
                    frame = delay / 40
                    look = int(frame // 2)
                    q, r = gather(prop, dp, look)
                    out["L" + str(delay)] = bridge(q, r, frame - look, True, True)[
                        0
                    ].astype("f")
                    records["L" + str(delay)] = time.process_time() - before
    assert all(np.isfinite(a).all() for k, a in out.items() if k != "nodes")
    records["total"] = time.process_time() - t0
    return out, records


def bootstrap():
    global nets
    nets = old.loadnets(False)


def run(i):
    batch = range(i, i + 30)
    while not all(
        (R / f"h{j}.npy").exists() and (R / f"v{j}.npy").exists() for j in batch
    ):
        time.sleep(2)
    p = [dict(np.load(R / f"p{j}.npz")) for j in batch]
    a, v = [np.stack([q[k] for q in p]) for k in ("a", "v")]
    f, h = [
        np.stack([np.load(R / f"{key}{j}.npy") for j in batch]) for key in ["v", "h"]
    ]
    out, m = infer(a, v, h)
    prev, log, c = old.infer(a, v, f, nets, ["ABCDE", "ABCDEF"])
    for k in prev:
        out["P" + k] = prev[k]
        m["P" + k] = log[k]
    np.savez(R / f"out{i}", **out)
    print(i, flush=True)
    return m


if __name__ == "__main__":
    for k in ["lock", "vision"]:
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/" + k + ".sha256"], check=True
        )
    for k, v in json.load(open("evidence/seal.json")).items():
        assert sha(R / k if k.endswith(("npy", "npz")) else Path(k)) == v
    (R / "opened").touch(exist_ok=False)
    with mp.get_context("spawn").Pool(2, initializer=bootstrap) as pool:
        logs = pool.map(run, range(0, 1200, 30), chunksize=1)
    Path("evidence/runtime.json").write_text(
        json.dumps({k: sum(x[k] for x in logs) for k in logs[0]})
    )
    Path("evidence/predictions.json").write_text(
        json.dumps({f.name: sha(f) for f in sorted(R.glob("out*.npz"))})
    )
