from common import *
import itertools

names = ["".join(x) for x in itertools.product("01", repeat=3)]


def run(i):
    a = read(Q, i)
    h, vis, uv = diagnostic(Q, i)
    z = np.load(Q / f"out{i}.npz")
    camera = z["camera"]
    match = np.load(Q / f"control{i}.npz")["match"]
    slots = np.arange(10)
    ids = np.load(Q / "groups.npz")["ids"][i : i + 30]
    X = np.load(Q / "Q.npy", mmap_mode="r")[i : i + 30, times + 50, :10]
    out = {}
    for c in (0, 1):
        mapper = lambda p: inverse(h, p) if c else geo.project(camera, p)
        out["drift" + str(c)] = (
            np.linalg.norm(mapper(uv) - X, axis=-1).max(-1) > 3
        ).mean(1) * 100
        for d in (0, 1):
            b = a.copy()
            m = match
            if d:
                known = match[..., None] == slots
                # preserve evidence from matched boxes. no jersey evidence for newly found crops
                b[:, :, :10] = np.take_along_axis(a, known.argmax(2)[..., None], 2)
                b[:, :, :10] = np.where(known.any(2)[..., None], b[:, :, :10], np.nan)
                b[:, :, 10:] = np.nan
                b[:, :, :10, 0] = np.where(vis, slots // 5, np.nan)
                b[:, :, :10, 1:3] = uv
                m = np.full_like(match, -1)
                m[:, :, :10] = np.where(vis, slots, -1)
            for ident in (0, 1):
                v = b.copy()
                if ident:
                    v[..., 3:8] = (m[..., None] >= 0) & (
                        m[..., None] % 5 == np.arange(5)
                    )
                    v[..., 13] = m >= 0
                xy = mapper(v[..., 1:3])
                v[..., 11:13] = xy
                v[..., 0] = np.where(
                    (xy[..., 0] > 44)
                    & (xy[..., 0] < 96)
                    & (xy[..., 1] > -2)
                    & (xy[..., 1] < 52),
                    v[..., 0],
                    np.nan,
                )
                p = decode(v)
                key = f"{c}{d}{ident}"
                if key == "000":
                    assert np.allclose(p, z["ABCDE"], atol=1e-5)
                out[key] = pair(p, ids)
    np.savez(R / f"factor{i}", **out)
    print(i, flush=True)


if __name__ == "__main__":
    from multiprocessing import Pool

    with Pool(2) as pool:
        pool.map(run, range(0, 1200, 30), chunksize=1)
    d = [np.load(R / f"factor{i}.npz") for i in range(0, 1200, 30)]
    ids = np.load(Q / "groups.npz")["ids"]
    y = pair(np.load(Q / "Q.npy", mmap_mode="r")[:, grid + 50], ids)
    results = {}
    for k in names:
        e = np.linalg.norm(np.concatenate([x[k] for x in d]) - y, axis=-1)
        worst = e.max((1, 2))
        results[k] = np.array(
            [
                (worst <= 5).mean() * 100,
                (e <= 5).mean() * 100,
                np.sqrt((e**2).mean()),
                np.concatenate([x["drift" + k[0]] for x in d]).mean(),
                np.sort(worst)[-120:].mean(),
                (worst > 20).sum(),
            ]
        )
    effects = {}
    for mask in names[1:]:
        effects[mask] = sum(
            v * np.prod([2 * int(b) - 1 for a, b in zip(mask, k) if a == "1"])
            for k, v in results.items()
        ) / 2 ** mask.count("0")
    assert np.allclose(
        results["000"][:5], [23.08, 87.83, 5.13, 17.15, 35.95], atol=0.005
    )
    write(
        "factor",
        dict(
            order="camera detections identity",
            metrics="whole named rmse drift tail over20",
            cells=results,
            effects=effects,
        ),
    )
