"""Multinomial first recognizable event and conditional conversion over lagged contexts."""

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .base import V6, ROOT, L, ARMS, read, csv, B
from veteran.skills_v10.matchups import decompose


def run():
    rows = []
    profiles = read("profiles")
    for arm in ARMS:
        prev = None
        for y in range(2016, 2027):
            h = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
            g = pd.read_parquet(ROOT / f"var/shotvalue/actions_{y}.parquet")
            if arm == "strict":
                h = h[h.trusted]
            # classify by first shot, retain all other possessions
            s = (
                g[g.shot]
                .sort_values(["game_id", "source_row", "action_id"])
                .drop_duplicates(["game_id", "source_row"])
            )
            h = h.merge(
                s[["game_id", "source_row", "made_points", "rim", "three"]].rename(
                    columns={"rim": "r", "three": "a"}
                ),
                on=["game_id", "source_row"],
                how="left",
                validate="1:1",
            )
            z = np.select(
                [
                    h.r.eq(True),
                    h.a.eq(True),
                    h.made_points.notna(),
                    h.giveaway.eq(1),
                    h.line.eq(1),
                ],
                [0, 2, 1, 3, 4],
                default=5,
            )
            made = h.made_points.fillna(0).gt(0).values
            p = profiles[(profiles.season == y) & (profiles.arm == arm)].set_index(
                "player_id"
            )

            def sides(keys, cols):
                return (
                    p[cols]
                    .reindex(h[keys].values.ravel())
                    .fillna(0)
                    .values.reshape(len(h), 5, -1)
                    .mean(1)
                )

            o = sides(L[:5], ["rate11", "upside11", "active11"])
            d = sides(L[5:], ["quick11", "set11", "rimshare11", "context11"])
            x = np.c_[o, h.home, h.q, d, o[:, 0, None] * d]
            prevdata = (x, z, made, h.available_at)
            if y >= 2018:
                tx, tz, tm, dates = prev
                take = np.flatnonzero(dates < h.available_at.min())[::3]
                targets = np.eye(6)[z]
                for name, n in [("offense", 5), ("context", 13)]:
                    sc = StandardScaler()
                    t = sc.fit_transform(tx[take, :n])
                    v = sc.transform(x[:, :n])
                    m = LogisticRegression(C=0.1, max_iter=300).fit(t, tz[take])
                    a = m.predict_proba(v)
                    b = np.zeros((len(z), 3))
                    models = []
                    for k in range(3):
                        ids = tz[take] == k
                        logistic = LogisticRegression(C=0.1, max_iter=300).fit(
                            t[ids], tm[take][ids]
                        )
                        models.append(logistic)
                        b[:, k] = logistic.predict_proba(v)[:, 1]
                    with (B / f"event_{arm}_{y}_{name}.pkl").open("wb") as f:
                        pickle.dump((sc, m, models), f)
                    if name == "offense":
                        a0 = a[:, :3]
                        b0 = b
                    sel, conv = decompose(a0, b0, a[:, :3], b)
                    ev = (a[:, :3] * b * [2, 2, 3]).sum(1)
                    np.testing.assert_allclose(
                        ev - (a0 * b0 * [2, 2, 3]).sum(1), sel + conv, atol=1e-9
                    )
                    rows.append(
                        [
                            arm,
                            y,
                            name,
                            len(z),
                            (z < 3).sum(),
                            ((targets - a) ** 2).sum(1).mean(),
                            -np.log(a[np.arange(len(z)), z]).mean(),
                            ((b[z < 3, z[z < 3]] - made[z < 3]) ** 2).mean(),
                            np.sqrt(((ev - h.made_points.fillna(0)) ** 2).mean()),
                            abs(sel).mean(),
                            abs(conv).mean(),
                            (z == 5).mean(),
                        ]
                    )
            prev = prevdata
            print(arm, y)
    csv(
        pd.DataFrame(
            rows,
            columns="arm season model n attempts category logloss conversion rmse selection suppression other".split(),
        ),
        "events",
    )


if __name__ == "__main__":
    run()
