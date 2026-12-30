"""Two-part rotation model and feasible allocations on projected roster support."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from veteran.skills_v6.features import water
from veteran.validation.score import Scores
from .base import B, TEAM, ARMS, OUT, PLAN, frame
from .features import ALL


def run():
    loc = OUT / "hurdle"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    rows = []
    for arm in ARMS:
        g = pd.read_parquet(B / f"cases/rotation__{arm}.parquet")
        m = frame("minutes").query("side=='after'")[TEAM + ["player_id", "allocated"]]
        g = g.merge(m, on=TEAM + ["player_id"], how="left", validate="1:1")
        g["mix"] = g.allocated.fillna(g.anchor)
        g["entry"] = g.before.eq(0).astype(float)
        g["exit"] = g.after.eq(0).astype(float)
        g["competition"] = g.groupby(TEAM).after.transform(lambda f: (f > 20).sum())
        g["shift"] = g.after - g.before
        g["played"] = g.actual.gt(0).astype(float)
        cols = ALL + ["entry", "exit", "before", "after", "shift", "competition"]
        g["hurdle"] = g.anchor
        g["projected"] = g.anchor
        g["prob"] = np.nan
        g["constant"] = np.nan
        for year in range(2019, 2027):
            test = g.season == year
            t = g[(g.season < year) & (g.label_at < g.loc[test, "cutoff"].min())]
            h = g[test]
            scaler = StandardScaler()
            x = scaler.fit_transform(t[cols].fillna(0)).clip(-4, 4)
            z = scaler.transform(h[cols].fillna(0)).clip(-4, 4)
            prob = (
                LogisticRegression(C=0.2, max_iter=300)
                .fit(x, t.played)
                .predict_proba(z)[:, 1]
            )
            active = t.played == 1
            mu = (
                Ridge(alpha=0.05 * len(t))
                .fit(x[active], t.actual[active])
                .predict(z)
                .clip(0, 48)
            )
            g.loc[test, "prob"] = prob
            g.loc[test, "constant"] = t.played.mean()
            g.loc[test, "hurdle"] = prob * mu
            for _, unit in g[test].groupby(TEAM):
                w = unit.hurdle.to_numpy() * unit.after.gt(0).to_numpy()
                if (w > 0).sum() >= 5:
                    g.loc[unit.index, "projected"] = water(w)
        a.panel(
            g,
            "minutes",
            arm,
            "anchor",
            [
                "hurdle",
                "projected",
                "mix",
                "v7_joint",
                "v6_joint",
                "v5_ensemble",
                "refit_V4",
            ],
            ["case_id"],
            None,
            "rmse",
            "opportunity",
            save=False,
        )
        h = g[g.prob.notna()].copy()
        h["actual"] = h.played
        a.panel(
            h,
            "appearance",
            arm,
            "constant",
            ["prob"],
            ["case_id"],
            None,
            "brier",
            "opportunity",
            save=False,
        )
        rows.append(
            g[
                TEAM
                + [
                    "player_id",
                    "case_id",
                    "cutoff",
                    "label_at",
                    "before",
                    "after",
                    "prob",
                    "actual",
                    "hurdle",
                    "projected",
                    "mix",
                ]
            ]
        )
    z = a.finish()
    z.to_csv(B / "rotation_scores.csv", index=False)
    pd.concat(rows).to_parquet(B / "allocation.parquet", index=False)


if __name__ == "__main__":
    run()
