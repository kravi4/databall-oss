"""Post-hoc tests of incremental rotation skill and support."""

import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from veteran.skills_v6.features import water
from veteran.validation.score import Scores
from .features import J, K
from .base import ARMS, B, ROOT, TEAM, OUT, PLAN, require


def run():
    loc = OUT / "rotation_audit"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    p.move_date = pd.to_datetime(p.move_date, utc=True)
    keys = TEAM + ["player_id"]
    arrivals = p[~p.released][keys].drop_duplicates().assign(arrival=True)
    data = pd.read_parquet(B / "allocation.parquet")
    for arm in ARMS:
        f = pd.read_parquet(B / f"cases/rotation__{arm}.parquet")
        g = f.merge(
            data[keys + ["projected", "hurdle", "prob"]], on=keys, validate="1:1"
        ).merge(arrivals, on=keys, how="left", validate="m:1")
        g["entry"] = g.before.eq(0).astype(float)
        g["exit"] = g.after.eq(0).astype(float)
        g["competition"] = g.groupby(TEAM).after.transform(lambda f: (f > 20).sum())
        g["shift"] = g.after - g.before
        context = ["entry", "exit", "before", "after", "shift", "competition"]
        for variant, cols in [
            ("base", context),
            ("role", K + context),
            ("ability", J + context),
        ]:
            g[variant + "_only"] = g.anchor
            g[variant + "_cap"] = g.anchor
            for y in range(2019, 2027):
                h = g[g.season == y]
                t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
                scaler = StandardScaler()
                x = scaler.fit_transform(t[cols].fillna(0)).clip(-4, 4)
                z = scaler.transform(h[cols].fillna(0)).clip(-4, 4)
                play = t.actual.gt(0)
                prob = (
                    LogisticRegression(C=0.2, max_iter=300)
                    .fit(x, play)
                    .predict_proba(z)[:, 1]
                )
                mu = (
                    Ridge(alpha=0.05 * len(t))
                    .fit(x[play], t.actual[play])
                    .predict(z)
                    .clip(0, 48)
                )
                g.loc[h.index, variant + "_only"] = prob * mu
                for _, z in g.loc[h.index].groupby(TEAM):
                    w = z[variant + "_only"].to_numpy() * z.after.gt(0).to_numpy()
                    if (w > 0).sum() >= 5:
                        g.loc[z.index, variant + "_cap"] = water(w)
        for name, mask in [
            ("all", g.anchor.notna()),
            ("arrivals", g.arrival.eq(True)),
            ("returning", g.before.gt(0) & g.after.gt(0) & g.arrival.isna()),
            ("outgoing", g.exit.eq(1)),
        ]:
            z = g[mask]
            if z.empty:
                continue
            for base, candidate in [
                (
                    "anchor",
                    [
                        "hurdle",
                        "projected",
                        "base_only",
                        "base_cap",
                        "role_only",
                        "ability_only",
                    ],
                ),
                ("base_only", ["hurdle"]),
                ("base_cap", ["projected"]),
            ]:
                a.panel(
                    z,
                    name + "_" + base,
                    arm,
                    base,
                    candidate,
                    ["case_id"],
                    None,
                    "rmse",
                    "audit",
                    save=False,
                )
        require(g.hurdle.notna().all(), "missing")
        g.to_parquet(B / f"audit_{arm}.parquet", index=False)
    z = a.finish()
    z.to_csv(B / "rotation_audit.csv", index=False)


if __name__ == "__main__":
    run()
