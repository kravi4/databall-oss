"""Partial employment state with observed transitions and a synthetic semi-Markov stress test."""

import numpy as np
import pandas as pd


def infer(obs, hazard=(0.02, 0.1, 0.24), sensitivity=0.92):
    # Absorbing exit. First two duration bins are one step each, tail repeats.
    a, b, c = hazard
    A = np.array([[0, 1 - a, 0, a], [0, 0, 1 - b, b], [0, 0, 1 - c, c], [0, 0, 0, 1.0]])
    like = np.array([sensitivity] * 3 + [1 - sensitivity])
    E = np.array([like if x == 1 else 1 - like if x == 0 else np.ones(4) for x in obs])
    p = np.array([1.0, 0, 0, 0])
    q = np.ones(4)
    F = []
    B = []
    back = []
    path = np.log(np.clip(p, 1e-200, 1))
    for i, e in enumerate(E):
        if i:
            p = p @ A
            v = path[:, None] + np.log(np.clip(A, 1e-200, 1))
            back.append(v.argmax(axis=0))
            path = v.max(axis=0)
        path += np.log(e)
        p = p * e
        p /= p.sum()
        F.append(p)
    for e in reversed(E):
        B.append(q)
        q = A @ (q * e)
        q /= q.sum()
    S = np.array(F) * np.array(B[::-1])
    S /= S.sum(axis=1)[:, None]
    states = [path.argmax()]
    for b in back[::-1]:
        states.append(b[states[-1]])
    return np.array(F)[:, -1], S[:, -1], np.array(states[::-1]) == 3


def simulate(out):
    rng = np.random.default_rng(3817)
    data = []
    for trial in range(500):
        left = False
        truth = []
        obs = []
        for k in range(20):
            if k > 0 and rng.random() < [0.02, 0.1, 0.24][min(k - 1, 2)]:
                left = True
            truth.append(left)
            obs.append(
                None
                if rng.random() < 0.3
                else int(rng.random() < (0.08 if left else 0.92))
            )
        f, s, v = infer(obs)
        assert np.allclose(f[:8], infer(obs[:8])[0]) and np.all(
            np.diff(v.astype(int)) >= 0
        )
        for name, p in [("filtered", f), ("smooth", s), ("path", v.astype(float))]:
            data.append(
                [
                    name,
                    trial,
                    np.mean((p - np.array(truth)) ** 2),
                    np.mean((p > 0.5) == truth),
                ]
            )
    pd.DataFrame(data, columns="mode trial brier accuracy".split()).groupby("mode")[
        ["brier", "accuracy"]
    ].mean().to_csv(out / "duration.csv")
