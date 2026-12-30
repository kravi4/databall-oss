"""Synthetic assignments based on offensive style similarity. Conditional shots only."""

import pandas as pd
import numpy as np
from .base import ROOT, L, ARMS, prior, csv


def transport(o, d):
    a = np.exp(-6 * (o[:, :, None] - d[:, None, :]) ** 2)
    for _ in range(15):
        a /= a.sum(1, keepdims=True)
        a /= a.sum(2, keepdims=True)
    return a


def decompose(p, q, P, Q):
    v = np.array([2.0, 2.0, 3.0])
    return ((P - p) * (q + Q) / 2 * v).sum(1), ((Q - q) * (P + p) / 2 * v).sum(1)


def run():
    rows = []
    rng = np.random.default_rng(10402)
    profile = prior("profiles")
    for arm in ARMS:
        off = defender = lp = lq = None
        for y in range(2015, 2027):
            g = pd.read_parquet(ROOT / f"var/shotvalue/actions_{y}.parquet")
            g = g[g.shot.eq(1) & (g.trusted if arm == "strict" else True)].copy()
            g = g[(g[L[:5]].values == g.actor.values[:, None]).sum(1) == 1]
            shot = np.eye(3)[np.where(g.three, 2, np.where(g.rim, 0, 1))]
            made = shot * g.made_points.gt(0).values[:, None]
            mu = shot.mean(0)
            q = made.sum(0) / shot.sum(0)
            if y >= 2018:
                b = (
                    profile.query("arm==@arm and season==@y")
                    .set_index("player_id")
                    .spacing9
                )
                style = (
                    b.reindex(g[L].values.ravel())
                    .fillna(0.36)
                    .values.astype(float)
                    .reshape(-1, 10)
                )
                actor = (g[L[:5]].values == g.actor.values[:, None]).argmax(1)
                m = transport(style[:, :5], style[:, 5:])
                weights = m[np.arange(len(g)), actor]
                a = off.reindex(g.actor).fillna(0).values
                d = (
                    defender.reindex(g[L[5:]].values.ravel())
                    .fillna(0)
                    .values.reshape(-1, 5, 6)
                )
                p = np.clip(lp + a[:, :3], 0.001, 1)
                p /= p.sum(1, keepdims=True)
                r = np.clip(lq + a[:, 3:], 0.01, 0.99)
                for name, e in [
                    ("shooter", np.zeros_like(a)),
                    ("uniform", d.mean(1)),
                    ("transport", (weights[:, :, None] * d).sum(1)),
                    (
                        "random",
                        (rng.dirichlet(np.ones(5), size=len(g))[:, :, None] * d).sum(1),
                    ),
                    ("shuffled", d.mean(1)[rng.permutation(len(g))]),
                ]:
                    P = np.clip(p + e[:, :3], 0.001, 1)
                    P /= P.sum(1, keepdims=True)
                    Q = np.clip(r + e[:, 3:], 0.01, 0.99)
                    sel, conv = decompose(p, r, P, Q)
                    ep = (P * Q * [2, 2, 3]).sum(1)
                    np.testing.assert_allclose(
                        ep - (p * r * [2, 2, 3]).sum(1), sel + conv, atol=1e-9
                    )
                    rows.append(
                        [
                            arm,
                            y,
                            name,
                            len(g),
                            ((P - shot) ** 2).sum(1).mean(),
                            ((Q * shot - made) ** 2).sum(1).mean(),
                            ((ep - g.made_points) ** 2).mean() ** 0.5,
                            abs(sel).mean(),
                            abs(conv).mean(),
                            abs(m.sum(1) - 1).max(),
                        ]
                    )
            use = g.available_at.lt(pd.Timestamp(f"{y}-06-01", tz="UTC")).values
            mu = shot[use].mean(0)
            q = made[use].sum(0) / shot[use].sum(0)

            def summarize(ids, n):
                k = len(ids) // len(g)
                h = pd.DataFrame(np.repeat(np.c_[shot, made], k, axis=0), index=ids)
                h = h[np.repeat(use, k)].groupby(level=0).sum()
                x = h.values[:, :3]
                return pd.DataFrame(
                    np.c_[
                        (x - x.sum(1, keepdims=True) * mu)
                        / (x.sum(1, keepdims=True) + n),
                        (h.values[:, 3:] - x * q) / (x + n / 3),
                    ],
                    index=h.index,
                )

            lp, lq = mu, q
            off = summarize(g.actor.values, 100)
            defender = summarize(g[L[5:]].values.ravel(), 2000)
            print(arm, y)
    csv(
        pd.DataFrame(
            rows,
            columns="arm season model n category conversion points selection suppression error".split(),
        ),
        "shots",
    )


if __name__ == "__main__":
    run()
