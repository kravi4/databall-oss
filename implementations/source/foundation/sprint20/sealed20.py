import numpy as np, os, hashlib, json
from pathlib import Path


def cap(x, b):
    return x * np.minimum(
        1, b / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))
    )


def generate():
    n = 1200
    r = np.arange(n)[:, None]
    u = np.stack([np.random.default_rng(i).random(180) for i in range(209000, 210200)])
    perm = lambda i: u[:, i : i + 5].argsort(1)
    off, defn, m, route = map(perm, [0, 5, 10, 15])
    a = (
        np.array([[57, 20], [70, 7], [77, 42], [84, 17], [84, 31]])
        + (u[:, 20:30].reshape(n, 5, 2) - 0.5) * 8
    )
    b = a + (u[:, 30:40].reshape(n, 5, 2) - 0.5) * 27
    c = 0.7 * a[r, route] + 0.3 * a
    finish = np.roll(a, 1, axis=1) * 0.55 + 0.45 * c
    # break periodic association with erased slots
    call = 1 + u[:, 40].argsort().argsort() % 4
    start = 8 + (u[:, 41] * 7).astype(int)
    end = start + 9 + (u[:, 42] * 9).astype(int)
    p = a.copy()
    d = a[r, m] + [2, 0]
    v = d * 0
    X = []
    E = []
    A = []
    for k in range(40):
        z = k / 39
        target = (
            (1 - z) ** 3 * a
            + 3 * z * (1 - z) ** 2 * b
            + 3 * z * z * (1 - z) * c
            + z**3 * finish
        )
        target[:, 0, 1] += np.sin(k * 0.37) * 4
        target[:, 2] += (
            (target[:, 1] - target[:, 2]) * 0.45 * np.exp(-(((k - 12) / 5) ** 2))
        )
        p = np.clip(p + cap(target - p, 2.9), [1, 1], [93, 49])
        ball = p[np.arange(n), route[:, k // 10]]
        act = np.where(
            k < start, 0, np.where(k < end, call, np.where(k < end + 5, 5, 0))
        )
        idx = m.copy()
        idx[act == 1, :2] = idx[act == 1, :2][:, ::-1]
        idx[act == 2, 1] = idx[act == 2, 0]
        idx[act == 3] = np.roll(idx[act == 3], -1, axis=1)
        q = p[r, idx]
        dest = q + cap([89, 25] - q, 2 + 2 * u[:, 43:48, None])
        dest[act == 4, 2] = 0.8 * ball[act == 4] + 0.2 * dest[act == 4, 2]
        aim = dest - d
        v = cap(
            0.35 * v
            + cap(aim, 1)
            * np.sqrt(np.linalg.norm(aim, axis=2, keepdims=True))
            * (0.42 + 0.41 * u[:, 48:53, None]),
            3.4,
        )
        d = np.clip(d + v, [1, 1], [93, 49])
        labels = off.argsort(1)[r, idx]
        labels[act == 4, 2] = 5
        X.append(np.concatenate([p[r, off], d[r, defn], ball[:, None]], 1))
        A.append(act)
        E.append(labels[r, defn])
    x = np.stack(X, 1).astype("f")
    x[u[:, 57] < 0.5, :, :, 0] = 94 - x[u[:, 57] < 0.5, :, :, 0]
    assert (
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :10], axis=1), axis=-1).max() < 3.61
        and len({v.tobytes() for v in x}) == n
    )
    j = np.arange(n) % 10
    ids = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    return dict(x=x, j=j, ids=ids, edge=np.stack(E, 1), a=np.stack(A, 1), call=call)


if __name__ == "__main__":
    z = generate()
    assert all(np.array_equal(z[k], v) for k, v in generate().items())
    f = Path(os.environ["M"]) / "H.npz"
    with f.open("xb") as out:
        np.savez(out, **z)
    f.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                seeds=[209000, 210199],
                mask=z["ids"].tolist(),
                sha=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    )
