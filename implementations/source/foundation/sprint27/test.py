from recover import *
from percept import render, detect
from sim import sha


def replay():
    d = Path(os.environ["D26"])
    z = np.load(d / "group.npz")
    truth = np.load(d / "N.npy", mmap_mode="r")
    rowsout = []
    for start in range(0, 1200, 100):
        sl = slice(start, start + 100)
        b = truth[sl, 0]
        s = z["ids"][sl]
        obs = np.stack([np.load(d / f"p{i}.npy") for i in range(start, start + 100)])[
            :, z["times"] % 2 == 0
        ]
        ts = np.arange(0, 401, 2)
        x, _ = track(obs, b, ts)
        p = decode(refine(x, ts, 3), ts, nets)[0]
        rowsout.append(
            rows(pair(p, s), pair(truth[sl][:, grid], s), np.ones((100, 40), bool))
        )
    rr = np.concatenate(rowsout)
    assert np.allclose(rr, np.load(d / "rows.npz")["rate25"])
    print("N reproduced", stats(rr, z["call"] == 3), flush=True)


def smoke():
    u = np.load(os.environ["D26"] + "/N.npy", mmap_mode="r")
    W = dict(np.load(D / "weights.npz"))

    def fixture(i):
        obs = []
        params = []
        for tick in range(0, 401, 2):
            a, _, v, _ = detect(render(u[i, tick], i + 6000, tick / 25), W)
            obs.append(a)
            params.append(v if v is not None else [np.nan] * 3)
        return np.stack(obs), np.stack(params)

    o, v = map(np.stack, zip(*(fixture(j) for j in range(5))))
    ts = np.arange(201) * 2
    h = stabilize(v, ts)
    a = map_pixels(o, h)
    for i in range(5):
        idx = np.where(np.isfinite(h[i, :, 0]))[0][0]
        row, state, seq = convert_v27(a[i, idx], h[i, idx])
        assert len(row["boxes"]) and np.allclose(
            np.array(seq["p"])[:, 2:],
            a[i, idx, np.isfinite(a[i, idx, :, 0]), 11:13],
            atol=0.001,
        )

    def cold(o, v):
        a = map_pixels(o, stabilize(v, ts, "forward"))
        b = initialize(a[:, :1], ts[:1])[0]
        return track(a, b, ts)[0]

    base = cold(o, v)
    c = o.copy()
    c[:, 101:] = np.nan
    z = v.copy()
    z[:, 101:] = np.nan
    for lag in (0, 25):
        assert np.array_equal(
            decode(base, ts, [], lag)[0][:, grid + lag <= 200],
            decode(cold(c, z), ts, [], lag)[0][:, grid + lag <= 200],
        )

    def inputs(obs):
        selected = {k: obs[k] for k in ["pixels", "camera_fit"]}
        return cold(selected["pixels"], selected["camera_fit"])

    assert np.array_equal(
        inputs(dict(pixels=o, camera_fit=v, hidden=u[:5, 0])),
        inputs(dict(pixels=o, camera_fit=v, hidden=u[:5, 0] + 500)),
        equal_nan=True,
    )
    b, seen, _, _ = initialize(a[:, :26], ts[:26])
    x, c = evidence(a, ts)
    x[:, 0] = b
    x = repair(x, ts)
    p, var = decode(x, ts, nets)
    assert np.isfinite(p).all() and (var > 0).all()
    print(
        "V27 roundtrip, no hidden coordinate input, causal, fixed lag and finite output passed",
        seen.mean(),
        np.mean(norm(p - u[:5, grid, :10])),
        flush=True,
    )


if __name__ == "__main__":
    nets = loadnets(False)
    smoke()
    replay()
