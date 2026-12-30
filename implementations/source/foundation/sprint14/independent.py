"""Orbit-and-probe possessions. No imports from the primary simulator."""

import os, numpy as np, hashlib
from pathlib import Path

T = Path(os.environ["T"])


def mag(a):
    return np.linalg.norm(a, axis=-1, keepdims=True)


def limit(a, b):
    return a * np.minimum(1, b / (1e-9 + mag(a)))


def sequence(seed, n, challenge=False):
    rng = np.random.default_rng(seed)
    # Persistent lanes, timing, preferred depth, matchup and agility across four windows
    lane = rng.random((n, 5)).argsort(1)
    de = rng.random((n, 5)).argsort(1)
    speed = rng.uniform(9, 16, (n, 10, 1))
    reach = rng.uniform(0.8, 1.3, (n, 5, 1))
    phase = rng.uniform(0, 6.28, (n, 5))
    freq = rng.uniform(0.06, 0.16, (n, 5))
    r = np.arange(n)
    bias = rng.uniform(-3, 3, (n, 5))
    sign = rng.choice([-1, 1], (n, 1, 1))
    episodes = []
    for w in range(4):
        phase = phase + rng.uniform(-0.6, 0.6, (n, 5))
        dr = rng.uniform(-1.6, 1.6, (n, 5))
        arc = (lane - 2) * 0.55
        zone = np.stack([86 - (23 + bias) * np.cos(arc), 25 + 20 * np.sin(arc)], 2)
        match = de.copy()
        p = np.concatenate([zone, zone[r[:, None], match] + [4.6, 0]], 1)
        vel = np.zeros_like(p)
        handler = rng.integers(5, size=n)
        start = rng.integers(6, 14, n)
        end = rng.integers(22, 30, n)
        frames = []
        balls = []
        for k in range(40):
            a = freq * k + phase
            drive = (k > start) & (k < end)
            target = zone + np.stack([4 * np.sin(a) + dr, 2.6 * np.cos(a * 1.4)], 2)
            target[r, handler] += (
                drive[:, None] * ([86, 25] - target[r, handler]) * 0.58
            )
            # Exchange at a nearby crossing or recover to a soft zone
            near = mag(p[:, :5] - p[r, handler][:, None])[..., 0]
            near[r, handler] = 1e3
            other = near.argmin(1)
            swap = (k == end - 4) & (near.min(1) < (19 if challenge else 13))
            match = np.where(
                swap[:, None],
                np.where(
                    match == handler[:, None],
                    other[:, None],
                    np.where(match == other[:, None], handler[:, None], match),
                ),
                match,
            )
            mark = p[r[:, None], match]
            defend = mark + limit([89, 25] - mark, 4 * reach)
            helpweight = (0.48 if challenge else 0.17) * drive[:, None, None]
            defend += helpweight * (p[r, handler][:, None] - defend)
            diff = p[:, :, None] - p[:, None]
            rep = (diff / (mag(diff) + 0.05) * np.maximum(0, 4.4 - mag(diff))).sum(2)
            desired = np.concatenate([target, defend], 1)
            # Damped spring plus spacing force
            acc = limit(5 * (desired - p) - 3.6 * vel + 13 * rep, 30)
            vel = limit(vel + 0.2 * acc, speed)
            p = p + 0.2 * vel
            frames.append(p.copy())
            balls.append(
                p[r, handler]
                + np.stack(
                    [
                        0.85 * np.cos(k * 0.8 + phase[:, 0]),
                        1.2 * np.sin(k * 0.8 + phase[:, 0]),
                    ],
                    1,
                )
            )
            if k == 19:
                # choose a pass into space at the next phase
                handler = other
        arr = np.stack(frames, 1)
        ball = np.stack(balls, 1)
        ball[:, 19:24] = np.linspace(ball[:, 18], ball[:, 24], 7, axis=1)[:, 1:-1]
        x = np.concatenate([arr, ball[:, :, None]], 2)
        x[..., 0] = 47 + sign * (x[..., 0] - 47)
        episodes.append(x.astype("f"))
    return np.stack(episodes, 1)


def accepted(a):
    x = a[:, :, :, :10]
    i, j = np.triu_indices(10, 1)
    v = np.diff(a, axis=2) * 5
    return (
        ((a >= 0) & (a <= [94, 50])).all((1, 2, 3, 4))
        & (mag(x[:, :, :, i] - x[:, :, :, j]).min((1, 2, 3, 4)) >= 1.5)
        & (mag(v[:, :, :, :10]).max((1, 2, 3, 4)) < 18.01)
        & (mag(np.diff(v[:, :, :, :10], axis=2) * 5).max((1, 2, 3, 4)) < 32.01)
        & (mag(v[:, :, :, 10]).max((1, 2, 3)) < 70.01)
    )


if __name__ == "__main__":
    for i, (name, n) in enumerate(
        [("trainB", 1800), ("valB", 400), ("transfer", 600), ("zone", 300)]
    ):
        a = []
        count = 0
        dropped = 0
        while count < n:
            seed = 15000000 + i * 10000 + len(a)
            z = sequence(seed, 128, i == 3)
            if not a:
                assert np.array_equal(z, sequence(seed, 128, i == 3))
            keep = accepted(z)
            a.append(z[keep])
            count += int(keep.sum())
            dropped += int((~keep).sum())
            if len(a) > 100:
                raise ValueError("low acceptance")
        x = np.concatenate(a)[:n]
        np.save(T / name, x)
        print(name, n, dropped, count - n, flush=True)
