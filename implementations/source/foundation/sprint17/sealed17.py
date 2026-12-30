import numpy as np, os, json, hashlib
from pathlib import Path

N = 1200


def cap(v, b):
    return v * np.minimum(
        1, b / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    )


def make():
    # independent episode parameters and innovations
    u = np.stack([np.random.default_rng(i).random(400) for i in range(177000, 178200)])
    r = np.arange(N)
    home = np.array([[58, 25], [68, 9], [67, 41], [82, 7], [81, 43]])[
        u[:, :5].argsort(1)
    ] + 6 * (u[:, 5:15].reshape(N, 5, 2) - 0.5)
    guard = u[:, 15:20].argsort(1)
    pace = 11 + 6 * u[:, 20:30, None]
    mass = 0.48 + 0.34 * u[:, 30:40, None]
    allx = []
    for w in range(4):
        a = u[:, 40 + w * 85 : 125 + w * 85]
        attack = (a[:, 0] * 5).astype(int)
        defense = (a[:, 1] * 3).astype(int) + 5
        actor, buddy = a[:, 2:7].argsort(1)[:, :2].T
        onset = (a[:, 7:9] * 16).astype(int) + 4
        end = onset + 7 + (a[:, 9:11] * 10).astype(int)
        broken = a[:, 11] < 0.18
        flip = a[:, 12] < 0.5
        start = home + 5 * (a[:, 13:23].reshape(N, 5, 2) - 0.5)
        rim = np.array([89, 25])
        p = np.concatenate(
            [start, 0.76 * start[r[:, None], guard] + 0.24 * rim], 1
        ).clip([1, 1], [93, 49])
        v = np.zeros_like(p)
        A = guard.argsort(1)[r, actor]
        B = guard.argsort(1)[r, buddy]
        handler = np.where(attack == 4, actor, buddy)
        other = np.where(handler == actor, buddy, actor)
        frames = []
        for t in range(40):
            active = (onset <= t) & (end > t)
            ball = p[r, handler]
            progress = ((t - end[:, 0] + 3) / 5).clip(0, 1)[:, None]
            progress = np.where(broken[:, None], 0, progress)
            ball = ball * (1 - progress) + p[r, other] * progress
            frames.append(np.concatenate([p, ball[:, None]], 1))
            goal = home + 3 * np.sin(a[:, 23:33].reshape(N, 5, 2) * 6 + t * 0.14)
            actions = np.stack(
                [
                    p[r, buddy] + [2, 1],
                    np.broadcast_to(rim, (N, 2)),
                    ball,
                    home[r, actor] * [1, -1] + [0, 50],
                    0.9 * rim + 0.1 * p[r, actor],
                ],
                1,
            )
            choice = actions[r, attack]
            choice = np.where(
                (broken & (t > onset[:, 0] + 3))[:, None], start[r, actor], choice
            )
            goal[r, actor] = np.where(active[:, 0, None], choice, goal[r, actor])
            defgoal = (
                0.8 * (p[r[:, None], guard] + 0.22 * v[r[:, None], guard]) + 0.2 * rim
            )
            defgoal += a[:, 33:38, None] * 0.23 * (ball[:, None] - defgoal)
            swap = active[:, 1] & (defense == 5)
            defgoal[r, A], defgoal[r, B] = np.where(
                swap[:, None], defgoal[r, B], defgoal[r, A]
            ), np.where(swap[:, None], defgoal[r, A], defgoal[r, B])
            defgoal[r, A] = np.where(
                (active[:, 1] & (defense == 6))[:, None], ball + [0, 2], defgoal[r, A]
            )
            defgoal[r, B] = np.where(
                (active[:, 1] & (defense == 7))[:, None],
                0.5 * (rim + ball),
                defgoal[r, B],
            )
            diff = p[:, :, None] - p[:, None]
            force = (diff / (1 + (diff**2).sum(-1, keepdims=True)) ** 2).sum(2) * 11
            force += np.concatenate([goal, defgoal], 1) - p
            v = cap(mass * v + cap(force, 5.2), pace)
            p = (p + 0.2 * v).clip([0.5, 0.5], [93.5, 49.5])
        x = np.stack(frames, 1)
        x[flip, :, :, 0] = 94 - x[flip, :, :, 0]
        allx.append(x.astype("f"))
    return np.stack(allx, 1), np.stack([attack, defense], 1), onset, end


if __name__ == "__main__":
    path = Path(os.environ["J"]) / "E.npz"
    assert not path.exists()
    x, a, b, c = make()
    assert all(np.array_equal(v, w) for v, w in zip((x, a, b, c), make()))
    assert (
        (x >= 0).all()
        and (x <= [94, 50]).all()
        and np.linalg.norm(np.diff(x[:, :, :, :10], axis=2), axis=-1).max() < 3.401
    )
    assert len({hashlib.sha256(v.tobytes()).digest() for v in x[:, -1]}) == N
    j = np.random.default_rng(17295).permutation(np.arange(N) % 10)
    np.savez(path, x=x[:, -1], h=x[:, :3], j=j, a=a, b=b, c=c)
    path.chmod(0o400)
    Path("evidence/seal.json").write_text(
        json.dumps(
            dict(
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                mask=j.tolist(),
                count=N,
                first=177000,
            )
        )
    )
