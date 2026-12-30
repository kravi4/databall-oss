import numpy as np, hashlib, json, os
from pathlib import Path


def cap(v, s):
    return v * np.minimum(
        1, s / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-9)
    )


def generate():
    n = 1200
    r = np.arange(n)[:, None]
    u = np.stack([np.random.default_rng(i).random(400) for i in range(221000, 222200)])

    def order(i):
        return u[:, i : i + 5].argsort(1)

    off, defn, match = map(order, [0, 5, 10])
    speed = 1.55 + 1.72 * u[:, 15:25, None]
    inertia = 0.25 + 0.47 * u[:, 25:35, None]
    home = (
        np.array([[58, 24], [69, 6], [82, 14], [82, 35], [70, 44]])
        + (u[:, 35:45].reshape(n, 5, 2) - 0.5) * 6
    )
    role = order(45)
    plays = []
    for play in range(4):
        h = 60 + 60 * play
        rng = u[:, h : h + 60]
        call = (
            (1 + rng[:, 0].argsort().argsort() % 4)
            if play < 3
            else (1 + rng[:, 0].reshape(10, 120).argsort(1).argsort(1).reshape(-1) % 4)
        )
        shift = 12 + (rng[:, 1] * 7).astype(int)
        end = shift + 10 + (rng[:, 2] * 7).astype(int)
        p = home + (rng[:, 3:13].reshape(n, 5, 2) - 0.5) * 5
        d = p[r, match] + [2, 0]
        v = np.zeros_like(p)
        dv = v.copy()
        dest = home[r, order(h + 13)]
        frames = []
        acts = []
        edges = []
        for t in range(48):
            # two moving waypoints and a staggered counter-cut
            w = np.clip((t - 6 - 6 * rng[:, 18:23, None]) / 22, 0, 1)
            goal = (1 - w) * home + w * dest
            goal += (
                np.sin(t * 0.35 + u[:, 310:315, None] * 6.28)
                * (rng[:, 23:33].reshape(n, 5, 2) - 0.5)
                * 7
            )
            goal[r[:, 0], role[:, 0], 1] = 25 + 17 * np.cos((t - 4) * 0.105)
            goal[r[:, 0], role[:, 1], 1] = 25 - 17 * np.cos((t - 4) * 0.105)
            v = cap(inertia[:, :5] * v + 0.28 * (goal - p), speed[:, :5])
            p = np.clip(p + v, [1, 1], [93, 49])
            ball = p[r[:, 0], role[:, min(t // 10, 4)]]
            active = (t >= shift) & (t < end)
            a = np.where(active, call, np.where((t >= end) & (t < end + 6), 5, 0))
            idx = match.copy()
            idx[a == 1, :2] = idx[a == 1, :2][:, ::-1]
            idx[a == 2, 2] = idx[a == 2, 0]
            rot = a == 3
            idx[rot] = np.roll(idx[rot], 1, axis=1)
            second = rot & (t >= shift + 6)
            idx[second] = np.roll(idx[second], 1, axis=1)
            q = p[r, idx]
            target = q + cap([89, 25] - q, 2 + 2.2 * u[:, 320:325, None])
            target[a == 4, 1] = ball[a == 4]
            dv = cap(inertia[:, 5:] * dv + 0.34 * (target - d), speed[:, 5:])
            d = np.clip(d + dv, [1, 1], [93, 49])
            label = off.argsort(1)[r, idx]
            label[a == 4, 1] = 5
            frames.append(np.concatenate([p[r, off], d[r, defn], ball[:, None]], 1))
            acts.append(a)
            edges.append(label[r, defn])
        plays.append(np.stack(frames, 1).astype("f"))
    x = np.stack(plays, 1)
    x[u[:, 350] < 0.5, :, :, :, 0] = 94 - x[u[:, 350] < 0.5, :, :, :, 0]
    ids = order(360) + 5 * (u[:, 365:366] > 0.5)
    assert (
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 3.61
    )
    assert len({a.tobytes() for a in x[:, -1]}) == n
    return dict(
        x=x[:, -1, 8:],
        pre=x[:, -1, :8],
        hist=x[:, :3, 8:],
        ids=ids,
        j=ids[:, 0],
        edge=np.stack(edges, 1)[:, 8:],
        a=np.stack(acts, 1)[:, 8:],
        call=call,
        roster=np.concatenate([off, 5 + defn], 1) + np.arange(n)[:, None] * 10,
    )


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = Path(os.environ["N"]) / "I.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                seeds=[221000, 222199],
                mask=z["ids"].tolist(),
                roster=z["roster"].tolist(),
                sha=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    )
