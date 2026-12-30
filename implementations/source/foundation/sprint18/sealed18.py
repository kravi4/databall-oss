import numpy as np, os, json, hashlib
from pathlib import Path


def limit(x, v):
    return x * np.minimum(
        1, v / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))
    )


def make():
    n = 1200
    u = np.stack(
        [np.random.default_rng(i).random(256) for i in range(188000, 188000 + n)]
    )
    r = np.arange(n)
    order = u[:, :5].argsort(1)
    speed = 1.6 + 1.8 * u[:, 5:15, None]
    mode = (u[:, 15:17] * 5).astype(int)
    delay = (1 + u[:, 17:19] * 6).astype(int)
    times = np.array([6, 21]) + (u[:, 19:21] * 4).astype(int)
    base = (
        np.array([[55, 25], [69, 7], [84, 14], [84, 36], [69, 43]])[order]
        + (u[:, 21:31].reshape(n, 5, 2) - 0.5) * 7
    )
    d = base + limit(np.array([89, 25]) - base, 4)
    v = np.zeros_like(d)
    states = []
    acts = []
    lags = []
    edges = []
    goals = [base, base[:, [1, 2, 0, 4, 3]], base[:, [3, 4, 2, 1, 0]]]
    for i in (1, 2):
        goals[i] = (
            0.66 * goals[i]
            + 0.34 * base
            + (u[:, 31 + i * 10 : 41 + i * 10].reshape(n, 5, 2) - 0.5) * 6
        )
        goals[i][:, 1] = 0.6 * goals[i][:, 1] + 0.4 * goals[i][:, 0]
    for k in range(40):
        i = min(1, k // 20)
        z = np.clip((k - 20 * i) / 19, 0, 1)
        w = z**3 * (10 - 15 * z + 6 * z * z)
        aim = (1 - w) * goals[i] + w * goals[i + 1]
        aim += 2 * np.sin(z * np.pi * 2) * (u[:, 70:80].reshape(n, 5, 2) - 0.5) * 2
        p = base if k == 0 else p + limit(aim - p, speed[:, :5])
        p = np.clip(p, [1, 1], [93, 49])
        ball = (
            p[:, 0] * (1 - w) + p[:, 1] * w
            if i == 0
            else p[:, 1] * (1 - w) + p[:, 2] * w
        )
        a = np.zeros(n, int)
        lag = np.zeros(n, int)
        for b in range(2):
            on = k >= times[:, b] + delay[:, b]
            a[on] = mode[on, b] + 1
            lag[on] = delay[on, b]
        idx = np.tile(np.arange(5), (n, 1))
        idx[a == 2, :2] = [1, 0]
        idx[a == 3, 1] = 0
        idx[a == 4] = [4, 0, 1, 2, 3]
        q = p[r[:, None], idx]
        dest = q + limit([89, 25] - q, 4)
        dest[a == 1, 2] = 0.35 * q[a == 1, 2] + 0.65 * ball[a == 1]
        dest[a == 5, 3] = q[a == 5, 3] + 0.2
        fail = (u[:, 85] < 0.16) & (k >= 17) & (k < 29)
        dest[fail, 4] = [83, 25]
        v = limit(
            v + limit((dest - d) * (0.14 + 0.24 * u[:, 86:91, None]) - v * 0.64, 0.85),
            speed[:, 5:],
        )
        d = np.clip(d + v, [1, 1], [93, 49])
        states.append(np.concatenate([p, d, ball[:, None]], 1))
        acts.append(a)
        lags.append(lag)
        edges.append(idx)
    x = np.stack(states, 1).astype("f")
    x[u[:, 100] < 0.5, :, :, 0] = 94 - x[u[:, 100] < 0.5, :, :, 0]
    assert (
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :10], axis=1), axis=-1).max() < 3.61
    )
    assert len({v.tobytes() for v in x}) == n
    return dict(
        x=x,
        j=r % 10,
        a=np.stack(acts, 1),
        delay=np.stack(lags, 1),
        edge=np.stack(edges, 1),
    )


if __name__ == "__main__":
    f = Path(os.environ["K"]) / "F.npz"
    z = make()
    assert all(np.array_equal(z[k], v) for k, v in make().items())
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                count=1200,
                mask=z["j"].tolist(),
                seeds=[188000, 189199],
                sha=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    )
