import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.special import softmax
from veteran.skills_v8.rotation import project, lineups, capped
from .base import U, B, read, prior, old, TEAM, ARMS, csv, save, KEY


def run():
    out = []
    scores = []
    units = []
    windows = []
    for arm in ARMS:
        keys = TEAM + ["player_id"]
        g = read("cases/rotation__" + arm).merge(
            old("rotations")[
                keys + ["arrival", "partial", "budget", "shared", "specialist"]
            ],
            on=keys,
            validate="1:1",
        )
        g["new"] = g.arrival.eq(True).astype(int)
        g["route"] = np.where(g.new, g.v9_joint, g.partial)
        g["shift10"] = g.after - g.before
        names = [
            "route",
            "partial",
            "shared",
            "specialist",
            "v9_joint",
            "v10_joint",
            "anchor",
        ]
        cols = [
            "route",
            "before",
            "after",
            "shift10",
            "new",
            "k_play",
            "k_time",
            "k_hurt",
        ] + U
        g["direct"] = g.route
        g["stack"] = g.route
        g["reserve"] = 0.0
        for y in range(2019, 2027):
            h = g[g.season == y]
            t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
            assert t.label_at.max() < h.cutoff.min()
            sc = StandardScaler()
            x = sc.fit_transform(t[cols].fillna(0)).clip(-4, 4)
            z = sc.transform(h[cols].fillna(0)).clip(-4, 4)
            mod = Ridge(alpha=len(t)).fit(x, t.actual - t.route)
            g.loc[h.index, "direct"] = (h.route + mod.predict(z)).clip(0, 48)
            g.loc[h.index, "reserve"] = (
                (240 - t.groupby(TEAM).actual.sum()).mean().clip(0, 96)
            )
            g.loc[h.index, "through10"] = str(t.label_at.max())
            w = {}
            for v in [0, 1]:
                a = t[t.new == v]
                u = h[h.new == v]
                w[v] = softmax(-a[names].sub(a.actual, axis=0).pow(2).mean().values / 3)
                g.loc[u.index, "stack"] = u[names].values @ w[v]
            with open(B / f"rotation_{arm}_{y}.pkl", "wb") as f:
                pickle.dump((cols, sc, mod, names, w), f)
        for key, h in g.groupby(TEAM):
            m = np.r_[h.direct, h.reserve.iloc[0] / 2, h.reserve.iloc[0] / 2]
            ok = np.r_[h.after.gt(0), True, True]
            v = np.r_[h.risk10.fillna(6).clip(2, 15), 10, 10]
            q = project(m, ok, 100 / v**2)
            g.loc[h.index, "balanced"] = q[:-2]
            g.loc[h.index, "equal"] = project(m, ok)[:-2]
            g.loc[h.index, "closed"] = project(m[:-2], ok[:-2])
            g.loc[h.index, "entropy"] = capped(np.where(ok, m.clip(0.01), 0), 240)[:-2]
            players = np.r_[h.player_id.astype(int), -1, -2]
            check = np.zeros(len(m))
            clock = 0
            for idx, d in lineups(q):
                units.append([*key, clock, d, *players[idx]])
                clock += d
                check[idx] += d
            assert np.max(abs(check - q)) < 1e-6 and abs(clock - 48) < 1e-6
            g.loc[h.index, "spare"] = q[-2:].sum()
        for name, h in [
            ("all", g),
            ("incoming", g[g.new == 1]),
            ("returning", g[g.new == 0]),
        ]:
            for k in names + [
                "direct",
                "balanced",
                "stack",
                "equal",
                "entropy",
                "closed",
                "budget",
            ]:
                e = h[k] - h.actual
                scores.append(
                    [
                        arm,
                        name,
                        k,
                        len(h),
                        e.mean(),
                        e.abs().mean(),
                        (e**2).mean() ** 0.5,
                    ]
                )
        out.append(g)
        c = (
            prior("joint_cases")
            .query("arm==@arm")
            .merge(read("profiles")[KEY + U], on=KEY, how="left", validate="m:1")
        )
        for hor, h in c.groupby("window"):
            p = h.copy()
            p["update"] = p.inc
            for y in range(2019, 2027):
                z = h[h.season == y]
                t = h[(h.season < y) & (h.closed < z.cutoff.min())]
                if not len(z) or len(t) < 30:
                    continue
                sc = StandardScaler()
                m = Ridge(alpha=len(t)).fit(
                    sc.fit_transform(t[U].fillna(0)), t.actual - t.inc
                )
                p.loc[z.index, "update"] = (
                    z.inc + m.predict(sc.transform(z[U].fillna(0)))
                ).clip(lower=0)
            windows.append(
                p[
                    [
                        "arm",
                        "season",
                        "rid",
                        "player_id",
                        "kind",
                        "window",
                        "actual",
                        "inc",
                        "paired",
                        "update",
                    ]
                ]
            )
    save(pd.concat(out), "rotations")
    save(pd.concat(windows), "windows")
    save(
        pd.DataFrame(
            units, columns=TEAM + ["start", "duration", "a", "b", "c", "d", "e"]
        ),
        "units",
    )
    z = pd.DataFrame(scores, columns="arm cohort model n bias mae rmse".split())
    csv(z, "rotation_scores")
    print(z[z.arm == "strict"].pivot(index="model", columns="cohort", values="rmse"))


if __name__ == "__main__":
    run()
