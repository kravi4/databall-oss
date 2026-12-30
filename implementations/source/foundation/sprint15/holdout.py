"""Independent open-loop via-point offense, reactive pursuit and timed ball flight."""

import numpy as np, os, hashlib, json
from pathlib import Path


def limit(d, b):
    return d * np.minimum(
        1, b / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
    )


def episode(i):
    r = np.random.default_rng(9150000 + i)
    speed = r.uniform(12, 19, (10, 1))
    lag = r.uniform(0.19, 0.48, (5, 1))
    base = np.array([[58, 25], [69, 6], [70, 44], [82, 14], [80, 35]]) + r.normal(
        0, 2, (5, 2)
    )
    role = r.permutation(5)
    guard = r.permutation(5)
    out = []
    for _ in range(4):
        off = base[role] + r.normal(0, 2, (5, 2))
        hoop = np.array([88.75, 25])
        via = off.copy()
        a, b, c = r.choice(5, 3, replace=False)
        via[b] = off[a] + [3, 2]
        via[a] = 0.6 * off[a] + 0.4 * hoop
        via[c] = hoop + r.normal(0, 3, 2)
        end = base[r.permutation(5)] + r.normal(0, 3, (5, 2))
        end[b] = hoop + [-5, r.uniform(-7, 7)]
        g = guard.copy()
        p = np.vstack(
            (off, off[g] + limit(hoop - off[g], 4) + r.normal(0, 1, (5, 2)))
        ).clip([1, 1], [93, 49])
        v = np.zeros_like(p)
        swap = r.random() < 0.54
        flight = r.integers(11, 25)
        frames = []
        for k in range(40):
            u = k / 39
            goal = (1 - u) ** 2 * off + 2 * u * (1 - u) * via + u**2 * end
            if k == 17 and swap:
                ids = np.flatnonzero((g == a) | (g == b))
                g[ids] = g[ids[::-1]]
            mark = p[g] + lag * v[g]
            defense = (
                mark
                + limit(hoop - mark, 3.8)
                + 0.14 * (p[a if k < flight else c] - mark)
            )
            d = p[:, None] - p[None]
            repel = (
                d * np.maximum(0, 2.7 - np.linalg.norm(d, axis=-1, keepdims=True))
            ).sum(1)
            want = limit(3 * (np.vstack((goal, defense)) - p) + 3 * repel, speed)
            v += limit(want - v, 5.6)
            new = p + 0.2 * v
            p = new.clip([0.5, 0.5], [93.5, 49.5])
            v[p != new] = 0
            if k == flight:
                origin = p[a].copy()
            ball = (
                p[a]
                if k < flight
                else origin + (p[c] - origin) * min(1, (k - flight) / 6)
            )
            frames.append(np.vstack((p, ball)))
        z = np.array(frames)
        if r.random() < 0.5:
            z[:, :, 0] = 94 - z[:, :, 0]
        out.append(z)
    return np.array(out, dtype="f")


if __name__ == "__main__":
    root = Path(os.environ["U"])
    path = root / "sealed.npz"
    assert not path.exists()
    x = np.stack([episode(i) for i in range(1200)])
    assert (
        np.array_equal(x[0], episode(0))
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= [94, 50]).all()
    )
    assert np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 3.801
    assert len({hashlib.sha256(a.tobytes()).digest() for a in x[:, -1]}) == 1200
    j = np.random.default_rng(91381).permutation(np.arange(1200) % 10)
    np.savez(path, x=x[:, -1], h=x[:, :3], j=j, seed=np.arange(9150000, 9151200))
    path.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                n=len(j),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                masks=j.tolist(),
                seed0=9150000,
            )
        )
    )
