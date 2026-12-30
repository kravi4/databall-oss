from pathlib import Path
import os, hashlib, json, numpy as np


def generate():
    n = 1200
    r = np.arange(n)
    rng = np.stack(
        [np.random.default_rng(i).random(600) for i in range(423000, 424200)]
    )
    idx = lambda j: rng[:, j : j + 5].argsort(1)
    o, d, m = map(idx, [0, 5, 10])
    sel = lambda x, i: x[r[:, None], i]

    def cap(x, h):
        return x * np.minimum(
            1, h / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))
        )

    home = (
        np.array([[60, 23], [69, 8], [69, 41], [84, 6], [84, 44]])
        + rng[:, 15:25].reshape(n, 5, 2) * 7
        - 3.5
    )
    speed = 1.8 + 1.32 * rng[:, 25:35, None]
    bias = 2 + 2 * rng[:, 35:40, None]
    plays = []
    for j in range(50, 530, 80):
        a = rng[:, j : j + 80]
        call = (a[:, 0] * 5).astype(int) + 1
        start = 14 + (a[:, 1] * 7).astype(int)
        finish = start + 13 + (a[:, 2] * 8).astype(int)
        p = home + 4 * (a[:, 3:13].reshape(n, 5, 2) - 0.5)
        b = sel(p, m) + [2, 0]
        v = np.zeros_like(p)
        u = v.copy()
        # independent waypoint schedules and curl radii
        mid = sel(home, idx(j + 13))
        dest = sel(home, idx(j + 18))
        eta = 11 + 11 * a[:, 23:28, None]
        who = idx(j + 28)
        f = []
        e = []
        events = []
        for i in range(48):
            target = np.where(i < eta, home, np.where(i < eta + 12, mid, dest))
            target = (
                0.8 * target
                + 0.2 * home
                + 4 * np.sin(0.23 * i + 6.28 * a[:, 33:43].reshape(n, 5, 2))
            )
            target[r, who[:, 1]] = np.where(
                ((i >= start - 5) & (i < start))[:, None],
                p[r, who[:, 0]] + [1, 2],
                target[r, who[:, 1]],
            )
            v = cap(0.6 * v + cap((target - p) * 0.31, 1.32), speed[:, :5])
            p = np.clip(p + v, [1, 1], [93, 49])
            ball = p[r, who[:, min(4, i // 10)]]
            active = (i >= start) & (i < finish)
            role = m.copy()
            sw = active & (call == 1)
            role[sw, 1:3] = m[sw, 1:3][:, ::-1]
            db = active & (call == 2)
            role[db, 4] = m[db, 0]
            for t in [0, 6, 11]:
                rot = active & (call == 3) & (i >= start + t)
                role[rot] = np.roll(role[rot], 1, axis=1)
            mark = sel(p, role)
            goal = mark + cap([89, 25] - mark, bias)
            fake = (i >= start - 4) & (i < start)
            goal[fake, 1] = 0.5 * goal[fake, 1] + 0.5 * goal[fake, 2]
            help = active & (call == 4)
            lost = active & (call == 5)
            goal[help, 3] = ball[help] * 0.72 + np.array([89, 25]) * 0.28
            goal[lost, 2] = [83, 25]
            u = cap(0.36 * u + cap((goal - b) * 0.5, 2.1), speed[:, 5:])
            b = np.clip(b + u, [1, 1], [93, 49])
            label = sel(o.argsort(1), role)
            label[help, 3] = 5
            label[lost, 2] = 5
            e.append(sel(label, d))
            events.append(
                np.where(active, call, np.where((i >= finish) & (i < finish + 5), 6, 0))
            )
            f.append(np.concatenate((sel(p, o), sel(b, d), ball[:, None]), 1))
        plays.append(np.stack(f, 1).astype("f"))
    x = np.stack(plays, 1)
    x[rng[:, 555] < 0.5, ..., 0] = 94 - x[rng[:, 555] < 0.5, ..., 0]
    ids = idx(540) + 5 * (rng[:, 550, None] < 0.5)
    assert (
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 3.14
    )
    assert len({a.tobytes() for a in x.reshape(-1, 48, 11, 2)}) == 7200
    return dict(
        x=x[:, -1, 8:],
        pre=x[:, -1, :8],
        hist=x[:, :5, 8:],
        ids=ids,
        edge=np.stack(e, 1)[:, 8:],
        event=np.stack(events, 1)[:, 8:],
        call=call,
        roster=np.c_[o, d + 5] + r[:, None] * 10 + 200000,
    )


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = Path(os.environ["Q"]) / "K.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                sha=hashlib.sha256(f.read_bytes()).hexdigest(), rosters=1200, plays=7200
            )
        )
    )
