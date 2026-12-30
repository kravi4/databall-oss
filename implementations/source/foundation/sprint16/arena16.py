import numpy as np, os, hashlib, json
from pathlib import Path


def simulate(seed):
    r = np.random.default_rng(seed)
    home = np.array([[59, 24], [70, 7], [71, 43], [83, 10], [83, 40]])[
        r.permutation(5)
    ] + r.normal(0, 2, (5, 2))
    mark = r.permutation(5)
    pace = r.uniform(11, 17, 10)
    turn = r.uniform(0.4, 0.9, 10)
    help = r.uniform(0.02, 0.23, (5, 1))
    z = []
    for play in range(11):
        g = mark.copy()
        p = home + r.normal(0, 2, (5, 2))
        p = np.vstack([p, p[g] * 0.78 + np.array([89, 25]) * 0.22]).clip(
            [1, 1], [93, 49]
        )
        theta = r.uniform(-np.pi, np.pi, 10)
        speed = np.zeros(10)
        roles = r.permutation(5)
        handler, receiver, screen, cut, fake = roles
        start = r.integers(12, 23)
        switch = r.random() < 0.42
        targets = home.copy()
        frames = []
        for i in range(40):
            if i == 3:
                targets[screen] = p[handler] + [3, 0]
                targets[cut] = [86, 25]
                targets[fake] = [77, 25]
                targets[receiver] = [72, 45 if p[receiver, 1] < 25 else 5]
            if i == 11:
                targets[fake] = home[fake]
                targets[handler] = [78, 23]
                if switch:
                    a = np.flatnonzero((g == screen) | (g == handler))
                    g[a] = g[a[::-1]]
            if i == start:
                origin = p[handler].copy()
                targets[screen] = [87, 25]
                targets[cut] = home[cut]
            f = np.clip((i - start) / 7, 0, 1)
            ball = (
                p[handler]
                if i < start
                else origin + (p[receiver] - origin) * (0.5 - 0.5 * np.cos(f * np.pi))
            )
            frames.append(np.vstack([p, ball]))
            defend = p[g] * 0.8 + np.array([89, 25]) * 0.2
            defend += help * (ball - defend)
            if i > start and switch:
                defend[g == receiver] = p[receiver] + [1, 0]
            diff = p[:, None] - p[None]
            drive = (
                np.vstack([targets, defend])
                - p
                + 2 * (diff * np.exp(-(diff**2).sum(2, keepdims=True) / 6)).sum(1)
            )
            angle = np.arctan2(drive[:, 1], drive[:, 0])
            yaw = (angle - theta + np.pi) % (2 * np.pi) - np.pi
            theta += yaw.clip(-turn, turn)
            goal = (
                pace
                * np.tanh(np.linalg.norm(drive, axis=1) / 5)
                * np.maximum(0, np.cos(yaw))
            )
            speed += (goal - speed).clip(-4, 3)
            p = (
                p + 0.2 * speed[:, None] * np.stack([np.cos(theta), np.sin(theta)], 1)
            ).clip([1, 1], [93, 49])
        a = np.array(frames)
        if r.random() < 0.5:
            a[:, :, 0] = 94 - a[:, :, 0]
        z.append(a)
    return np.array(z, dtype="f"), roles


if __name__ == "__main__":
    file = Path(os.environ["V"]) / "D.npz"
    assert not file.exists()
    x, roles = map(np.stack, zip(*(simulate(i) for i in range(161000, 162200))))
    assert (
        np.array_equal(x[0], simulate(161000)[0])
        and (x >= 0).all()
        and (x <= [94, 50]).all()
    )
    assert np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 3.401
    assert len({hashlib.sha256(a.tobytes()).digest() for a in x[:, -1]}) == 1200
    j = np.random.default_rng(16330).permutation(np.arange(1200) % 10)
    np.savez(file, x=x[:, -1], h=x[:, :10], roles=roles, j=j)
    file.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                sha=hashlib.sha256(file.read_bytes()).hexdigest(),
                mask=j.tolist(),
                first=161000,
                count=1200,
            )
        )
    )
