"""Generate small fictional prediction panels with known units, mismatches and support."""

import numpy as np
import pandas as pd
from portable import simulator
from examples import fixture


def synthetic(kind, i):
    r = np.random.default_rng(42000 + i)
    if kind in ("single", "pair", "ten", "masked"):
        k = {"single": 1, "pair": 2, "ten": 10, "masked": 11}[kind]
        rows = []
        for play in range(12):
            switch = play % 2
            x, *_ = simulator.play(42000 + i * 100 + play, (0, 1, switch, 0))
            mask = simulator.mask(x, play, False) if k == 11 else np.ones((40, k), bool)
            y = x[:, :k, :].astype(float)

            def forecast(s):
                e = np.cumsum(r.normal(size=y.shape), 0) * s
                return y + e

            ref, alt = forecast(0.48), forecast(0.37)
            if play == 0:
                alt[8, -1, 0] += 12
            for t in range(40):
                for j in range(k):
                    rows.append(
                        [
                            play,
                            "switch" if switch else "stay",
                            t,
                            j,
                            int(mask[t, j]),
                            *y[t, j],
                            *ref[t, j],
                            *alt[t, j],
                        ]
                    )
        return pd.DataFrame(
            rows, columns="play scenario frame slot hidden x y rx ry ax ay".split()
        )
    if kind == "span":
        rows = []
        for span in range(10):
            for t in range(20):
                x = 10 + span + t
                rows.append(
                    [
                        span,
                        t,
                        x,
                        20,
                        x + 7 * (span % 3 == 0 and t == 0),
                        20,
                        x + 7 * (span % 4 == 0 and t == 12),
                        20,
                        1,
                        1,
                        int(t >= 9 and span == 2),
                        int(t >= 10 and span == 5),
                    ]
                )
        return pd.DataFrame(
            rows,
            columns="span frame x y rx ry ax ay ref_valid alt_valid ref_token alt_token".split(),
        )
    if kind == "detection":
        return pd.DataFrame(
            [(j, 10, 6 + j % 3, 9, 8 + j % 2, 11) for j in range(8)],
            columns="image truth ref_hits ref_boxes alt_hits alt_boxes".split(),
        )
    if kind == "collective":
        return fixture(kind)
    if kind in ("volume", "finishing", "efficiency"):
        rows = []
        for j in range(4):
            for game in range(12):
                for arm in (0, 1):
                    n = 23 if j < 3 else 5
                    attempts = 6 - arm if j < 3 else 1
                    dunks = int((game + arm) % 3 == 0) + int(arm and j == 0)
                    fg = 2 * (dunks + r.binomial(attempts - dunks, 0.4))
                    rows.append(
                        [
                            j,
                            game,
                            arm,
                            n,
                            fg + 1,
                            attempts,
                            fg,
                            attempts * (1 + 0.09 * arm),
                            dunks,
                            int(arm and dunks > 0),
                        ]
                    )
        return pd.DataFrame(
            rows,
            columns="id game arm n points attempts fg expected dunks direct".split(),
        )
    if kind in ("search", "balanced"):
        rows = []
        for j in range(32):
            for n, channel in enumerate(["cut", "dunk", "layup", "lob", "rim"]):
                delta = r.normal() * (3 if n == 4 else 1)
                pos = r.binomial(12, 0.6 if delta > 0 else 0.4)
                hp = r.binomial(8, 0.58 if delta > 0 else 0.42)
                rows.append(
                    [
                        j,
                        channel,
                        delta,
                        0.5,
                        120,
                        12,
                        10,
                        pos,
                        12 - pos,
                        r.normal(delta * 0.5),
                        80,
                        8,
                        7,
                        hp,
                        8 - hp,
                        j % 2,
                        delta * 0.65,
                        0.8,
                        1.5,
                    ]
                )
        cols = "id channel delta se mass games ess pos neg held held_mass held_games held_ess held_pos held_neg novel theta sigma scale".split()
        return pd.DataFrame(rows, columns=cols).iloc[
            :, : None if kind == "balanced" else -3
        ]
    if kind in ("rank", "multi"):
        rows = []
        for j in range(40):
            n = 10 if kind == "rank" else 5
            raw = r.dirichlet(np.ones(n))
            actual = r.choice(n, p=raw)
            for h in range(n):
                rows.append([j, h, int(h == actual), 1 / n, raw[h]])
        return pd.DataFrame(
            rows, columns="case option actual control candidate".split()
        )
    if kind == "draws":
        rows = []
        for j in range(30):
            mu = r.normal()
            y = r.normal(mu, 3)
            for h in range(50):
                rows.append(
                    [
                        j,
                        h,
                        "summer" if j % 2 else "season",
                        y,
                        r.normal(0, 4),
                        r.normal(mu, 3),
                    ]
                )
        return pd.DataFrame(
            rows, columns="case draw phase actual control candidate".split()
        )
    size = 120
    x = r.normal(size=size)
    g = pd.DataFrame(
        dict(
            case=np.arange(size),
            actual=x + r.normal(size=size),
            control=x * 0.45,
            candidate=x * 0.8,
        )
    )
    if kind in ("annual", "binary"):
        p = 1 / (1 + np.exp(-x))
        g = g.assign(actual=r.binomial(1, p), control=0.5, candidate=p)
    if kind == "minutes":
        g = g.assign(
            roster=g.case // 10,
            actual=24,
            control=r.uniform(15, 36, size),
            candidate=r.uniform(18, 35, size),
        )
    if kind == "panel":
        g["target"] = "y" + (g.case % 9).astype(str)
    if kind in ("weighted", "history"):
        g["w"] = r.integers(1, 15, size)
    if kind in ("annual", "history"):
        g["season"] = 2015 + g.case % 12
    if kind == "interval":
        g = g.assign(
            lower=g.candidate - 1.6,
            upper=g.candidate + 1.6,
            issued="2020-01-01",
            closed="2020-01-02",
        )
    if kind == "stability":
        g = g.assign(
            second_offense=x + r.normal(size=size),
            second_defense=0.2 * x + r.normal(size=size),
        ).drop(columns="actual")
    return g
