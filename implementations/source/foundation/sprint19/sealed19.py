import numpy as np, hashlib, json, os
from pathlib import Path


def cap(x, r):
    return x * np.minimum(
        1, r / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))
    )


def generate():
    n = 1200
    u = np.stack([np.random.default_rng(i).random(160) for i in range(197000, 198200)])
    rows = np.arange(n)[:, None]
    ix = u[:, :5].argsort(1)
    dx = u[:, 5:10].argsort(1)
    m = u[:, 10:15].argsort(1)
    p = (
        np.array([[58, 25], [69, 6], [70, 44], [82, 15], [83, 35]])
        + (u[:, 15:25].reshape(n, 5, 2) - 0.5) * 6
    )

    def shade(x):
        return cap([89, 25] - x, 2 + 3 * u[:, 25:30, None])

    d = p[rows, m]
    d = d + shade(d)
    v = np.zeros_like(p)
    dv = v.copy()
    role = u[:, 30:35].argsort(1)
    speed = 1.1 + 2 * u[:, 35:40, None]
    mode = (u[:, 40] * 5).astype(int)
    start = 9 + (u[:, 41] * 10).astype(int)
    end = start + 6 + (u[:, 42] * 11).astype(int)
    omega = 0.11 + 0.16 * u[:, 43:48, None]
    phase = 6.28 * u[:, 48:53, None]
    frames = []
    edges = []
    calls = []
    for i in range(40):
        a = omega * i + phase
        steer = np.concatenate([np.cos(a), np.sin(a * 1.24)], 2)
        runner = role[:, 0]
        steer[rows[:, 0], runner] = ([89, 25] - p[rows[:, 0], runner]) * (
            0.045 if i > 13 else -0.04
        )
        diff = p[:, :, None] - p[:, None]
        repel = (
            cap(diff, 1)
            * np.maximum(0, 5 - np.linalg.norm(diff, axis=-1, keepdims=True))
        ).sum(2)
        v = cap(0.8 * v + 0.48 * steer + 0.22 * repel + 0.023 * ([72, 25] - p), speed)
        p = np.clip(p + v, [2, 2], [92, 48])
        ball = p[rows[:, 0], role[:, min(i // 12, 3)]]
        active = (i >= start) & (i < end)
        call = np.where(active, mode + 1, 0)
        ml = m.copy()
        ml[call == 1, :2] = ml[call == 1, :2][:, ::-1]
        ml[call == 2, 1] = ml[call == 2, 0]
        ml[call == 3] = np.roll(ml[call == 3], 1, axis=1)
        goal = p[rows, ml]
        goal = goal + shade(goal) + v[rows, ml] * u[:, 53:58, None]
        goal[call == 4, 2] = ball[call == 4]
        goal[call == 5, 3] = [85, 25]
        dv = cap(0.46 * dv + cap(goal - d, 4) * (0.24 + 0.36 * u[:, 58:63, None]), 3.3)
        d = np.clip(d + dv, [1, 1], [93, 49])
        labels = ix.argsort(1)[rows, ml]
        labels[call == 4, 2] = 5
        labels[call == 5, 3] = 5
        frames.append(np.concatenate([p[rows, ix], d[rows, dx], ball[:, None]], 1))
        edges.append(labels[rows, dx])
        calls.append(call)
    x = np.stack(frames, 1).astype("f")
    x[u[:, 64] < 0.5, :, :, 0] = 94 - x[u[:, 64] < 0.5, :, :, 0]
    assert (
        len({v.tobytes() for v in x}) == n
        and (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :10], axis=1), axis=-1).max() < 3.61
    )
    return dict(
        x=x, j=np.arange(n) % 10, edge=np.stack(edges, 1), call=np.stack(calls, 1)
    )


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = Path(os.environ["L"]) / "G.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                seeds=[197000, 198199],
                mask=z["j"].tolist(),
                sha=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    )
