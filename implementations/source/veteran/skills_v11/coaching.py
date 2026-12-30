"""Lineup changes and adaptive opportunity under coarsened historical eligibility."""

import numpy as np
import pandas as pd
import duckdb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from .base import V6, ROOT, read, save, csv, L, ARMS


def hazard():
    db = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    c = db.sql(
        'select end_year y,team_id team,coach from coaches qualify row_number() over(partition by end_year,team_id order by "order" desc)=1'
    ).df()
    names = {(r.y, r.team): r.coach for r in c.itertuples()}
    rows = []
    groups = []
    prev = {}
    rng = np.random.default_rng(11405)
    for y in range(2015, 2027):
        f = pd.read_parquet(V6.parent / f"pos_{y}.parquet").sort_values(
            ["game_id", "team", "source_row"]
        )
        for arm in ARMS:
            z = f if arm == "full" else f[f.trusted]
            units = np.sort(z[L[:5]].to_numpy(), axis=1)
            start = (
                np.r_[True, (units[1:] != units[:-1]).any(1)]
                | ~z.duplicated(["game_id", "team"]).values
            )
            age = z.groupby(start.cumsum()).cumcount() + 1
            g = pd.DataFrame(
                dict(
                    age=age.clip(upper=20),
                    period=z.q.clip(upper=4),
                    clock=(z.end_sec.clip(0, 720) // 120).astype(int),
                    team=z.team,
                    event=np.r_[start[1:], False],
                    game=z.game_id,
                )
            )
            g = g[z.duplicated(["game_id", "team"], keep="last")].copy()
            g["coach"] = g.team.map(
                {a: b for (yr, a), b in names.items() if yr == y - 1}
            ).fillna("unknown")
            g["change"] = g.team.map(
                {
                    i: names.get((y - 1, i)) != names.get((y - 2, i))
                    for i in g.team.unique()
                }
            )
            a = ["age", "period"]
            k = a + ["clock"]

            def stats(x, keys):
                return x.groupby(keys).event.agg(["sum", "size"])

            def pred(x, keys, anchor, s):
                v = stats(x, keys).reindex(pd.MultiIndex.from_frame(g[keys])).fillna(0)
                return (v["sum"].values + s * anchor) / (v["size"].values + s)

            if y >= 2018:
                t = prev[arm]
                p = t.event.mean()
                v9 = pred(t, a, p, 50)
                v10 = pred(t, k, v9, 100)

                # fit coarser periodic residual deviations on previous season only
                def shift(label, names):
                    m = t.groupby(["period", "clock", "age"]).event.transform("mean")
                    r = (t.event - m).groupby([t[label], t.clock]).agg(["sum", "size"])
                    h = r.reindex(pd.MultiIndex.from_arrays([names, g.clock])).fillna(0)
                    return (v10 + h["sum"].values / (h["size"].values + 500)).clip(
                        0.001, 0.999
                    )

                coaches = g.coach.unique()
                for label, x in [
                    ("league", np.full(len(g), p)),
                    ("age", v9),
                    ("clock", v10),
                    ("team", shift("team", g.team)),
                    ("coach", shift("coach", g.coach)),
                    (
                        "placebo",
                        shift(
                            "coach",
                            g.coach.map(dict(zip(coaches, rng.permutation(coaches)))),
                        ),
                    ),
                ]:
                    e = g.event.to_numpy(float)
                    ll = -e * np.log(x) - (1 - e) * np.log1p(-x)
                    for flag, mask in [
                        ("all", np.ones(len(g), bool)),
                        ("change", g.change.values),
                        ("stable", ~g.change.values),
                    ]:
                        if mask.any():
                            rows.append(
                                [
                                    arm,
                                    y,
                                    label,
                                    flag,
                                    mask.sum(),
                                    e[mask].mean(),
                                    x[mask].mean(),
                                    ((e[mask] - x[mask]) ** 2).mean(),
                                    ll[mask].mean(),
                                ]
                            )
                    if label == "clock":
                        groups.append(
                            g.assign(p=x)
                            .groupby(["period", "clock", "age"])
                            .agg(
                                n=("p", "size"),
                                forecast=("p", "mean"),
                                observed=("event", "mean"),
                            )
                            .reset_index()
                            .assign(season=y, arm=arm)
                        )
            # season-end coach maps only used once that season has passed
            g["coach"] = g.team.map({a: b for (yr, a), b in names.items() if yr == y})
            prev[arm] = g
        print(y)
    save(pd.concat(groups), "hazards")
    csv(
        pd.DataFrame(
            rows,
            columns="arm season model split n observed forecast brier logloss".split(),
        ),
        "hazard",
    )


def availability():
    h = read("history")
    rows = []
    coeff = []
    for arm in ARMS:
        g = h[h.arm == arm].sort_values(["player_id", "game_date"]).copy()
        g["last"] = g.groupby("player_id").active.shift().fillna(0.7)
        g["production"] = g.groupby("player_id").pra.shift().fillna(0)
        g["past"] = g.groupby("player_id").m.shift().fillna(0)
        g["previous"] = g.groupby("player_id").available_at.shift()
        g = g[g.previous.isna() | (g.previous < g.game_date)]
        for y in range(2018, 2027):
            z = g[g.season == y]
            t = g[(g.season < y) & (g.available_at < z.game_date.min()) & g.known]
            pred = {k: z[k].values for k in ["last", "v10", "active11"]}
            for key, cols in [
                ("short", ["active11", "short"]),
                ("medium", ["active11", "mid"]),
                ("long", ["active11", "long"]),
                ("all", ["active11", "short", "mid", "long", "past"]),
                (
                    "feedback",
                    ["active11", "short", "mid", "long", "past", "production"],
                ),
            ]:
                sc = StandardScaler()
                x = sc.fit_transform(t[cols])
                w = sc.transform(z[cols])
                m = LogisticRegression().fit(x, t.active)
                pred[key] = m.predict_proba(w)[:, 1]
                r = Ridge(alpha=len(t) / 10).fit(x, t.m)
                coeff.append(
                    [
                        arm,
                        y,
                        key,
                        len(z),
                        np.sqrt(np.mean((z.m - r.predict(w).clip(0, 48)) ** 2)),
                        r.coef_[-1],
                        m.coef_[0, -1],
                    ]
                )
            for k, p in pred.items():
                for mask, v in [
                    ("known", z.known.values),
                    ("ledger", np.ones(len(z), bool)),
                ]:
                    a = z.active.values[v]
                    u = np.clip(p[v], 0.0001, 0.9999)
                    rows.append(
                        [
                            arm,
                            y,
                            k,
                            mask,
                            len(a),
                            a.mean(),
                            u.mean(),
                            ((a - u) ** 2).mean(),
                            (-a * np.log(u) - (1 - a) * np.log1p(-u)).mean(),
                        ]
                    )
    csv(
        pd.DataFrame(
            rows,
            columns="arm season model mask n observed forecast brier logloss".split(),
        ),
        "activity",
    )
    csv(
        pd.DataFrame(coeff, columns="arm season model n minutes slope logodds".split()),
        "feedback",
    )


if __name__ == "__main__":
    hazard()
    availability()
