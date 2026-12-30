from prepare import O, R, query, keep
from recover import *
from learn import t
import time, subprocess, multiprocessing as mp

bank = "rate25 frontOnly single linear noRepair noFlow noAppearance noTemporalCamera jersey XXVI identityOnly".split()


def boot():
    global nets
    t.set_num_threads(1)
    nets = loadnets(False)


def coalition(a, ids, visible, B, D):
    if B:
        a[..., 3:8] = (ids[..., None] >= 0) & (ids[..., None] % 5 == np.arange(5))
    if D:
        named = np.where(
            a[..., 0, None] == 0, visible[:, :, None, :5], visible[:, :, None, 5:]
        )
        a[..., 3:8] = np.where(named, a[..., 3:8], 0)
    return a


def run(first):
    sl = slice(first, first + 100)
    ts = query
    for j in range(first, first + 100):
        while not (R / f"g{j}.npz").exists():
            time.sleep(1)
    z = [dict(np.load(R / f"g{j}.npz")) for j in range(first, first + 100)]
    perfect, h, ids, state = [
        np.stack([g[k] for g in z]) for k in ["out", "h", "ids", "state"]
    ]
    raw = np.stack(
        [np.load(O / f"p{j}.npz")["a"][keep] for j in range(first, first + 100)]
    )
    estimated = np.load(O / "camera.npy", mmap_mode="r")[sl]
    T = np.load(O / "O.npy", mmap_mode="r")[sl][:, ts + 50]
    s = np.load(O / "groups.npz")["ids"][sl]
    visible = state == 2
    returning = visible.copy()
    returning[:, 0] = False
    returning[:, 1:] &= ~visible[:, :-1]
    ball = T[:, :, 10].copy()
    fixes = np.where(returning[..., None], T[:, :, :10], np.nan)
    out = np.empty((64, 2, 100, 40, 2, 2), "f")
    assert np.isfinite(fixes[..., 0]).sum() == returning.sum()
    for code in range(16):
        A = code & 1
        B = code & 2
        C = code & 4
        D = code & 8
        a = map_pixels(perfect if A else raw, h if C else estimated)
        if C:
            reference = map_pixels(perfect, h)
            ok = np.isfinite(reference[..., 0])
            assert (
                np.max(
                    norm(
                        reference[..., 11:13][ok]
                        - T[:, :, :10][
                            np.arange(100)[:, None, None],
                            np.arange(201)[None, :, None],
                            ids[:, 1].clip(0),
                        ][ok]
                    )
                )
                < 0.2
            )
        a = coalition(a, ids[:, A], visible, B, D)
        init = initialize(a[:, :26], ts[:26])[0]
        x = evidence(a, ts)[0]
        x[:, 0] = init
        y = track(a, init, ts)[0]
        for k, motion in enumerate([x, y]):
            if D:
                motion[:, 1:, :10] = np.where(
                    visible[:, 1:, :, None], motion[:, 1:, :10], np.nan
                )
            q = refine(motion, ts, 3) if k else repair(motion, ts)
            for F in (0, 32):
                u = q.copy()
                if F:
                    u[:, :, :10] = np.where(returning[..., None], fixes, u[:, :, :10])
                for E in (0, 16):
                    if E:
                        u[:, :, 10] = ball
                    p = pair(decode(u, ts, nets)[0], s)
                    assert np.isfinite(p).all()
                    if not (code or E or F):
                        prev = np.load(O / (bank[k] + ".npy"))[sl]
                        drift = np.max(abs(p - prev))
                        assert drift < 0.001, drift
                    out[code + E + F, k] = p
    np.savez(
        R / f"part{first}.npz",
        p=out,
        state=state,
        returns=returning,
        matched=(ids[:, 0] >= 0).sum(),
        total=np.isfinite(raw[..., 0]).sum(),
    )
    print("finished", first, flush=True)


if __name__ == "__main__":
    for name in ["design", "lock"]:
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/" + name + ".sha256"], check=True
        )
    with mp.get_context("spawn").Pool(4, initializer=boot) as pool:
        pool.map(run, list(range(0, 1200, 100)), chunksize=1)
