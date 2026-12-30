"""Exploratory policy preserving arrival minutes. No model selection claims."""

import pandas as pd
import numpy as np
from .base import B, PLAN, ARMS, TEAM, OUT, require
from veteran.validation.score import Scores


def capped(w, total):
    w = np.asarray(w, float)
    if total < 1e-6:
        return np.zeros_like(w)
    require((w > 0).sum() * 48 >= total - 1e-5, "support")
    low = 0.0
    u = 48 / w[w > 0].min()
    for _ in range(45):
        m = (u + low) * 0.5
        if np.minimum(48, w * m).sum() < total:
            low = m
        else:
            u = m
    return np.minimum(48, w * u)


def run():
    loc = OUT / "routing"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    rows = []
    for arm in ARMS:
        g = pd.read_parquet(B / f"audit_{arm}.parquet")
        hit = g.arrival.eq(True)
        g["routed"] = g.hurdle.where(~hit, g.anchor)
        g["balanced"] = g.anchor
        g["feasible"] = False
        for key, u in g.groupby(TEAM):
            lock = hit.loc[u.index]
            budget = 240 - u.anchor[lock].sum()
            ix = u.index[(~lock) & u.after.gt(0)]
            w = g.loc[ix, "hurdle"].clip(lower=0.001)
            if budget < -1e-5 or len(ix) * 48 < budget - 1e-5:
                continue
            g.loc[u.index[~lock], "balanced"] = 0.0
            g.loc[ix, "balanced"] = capped(w, budget)
            g.loc[u.index, "feasible"] = True
        require(
            np.allclose(g.loc[hit, "balanced"], g.loc[hit, "anchor"]), "arrival gate"
        )
        require(np.allclose(g[g.feasible].groupby(TEAM).balanced.sum(), 240), "cap")
        for name, mask in [
            ("all", g.anchor.notna()),
            ("returning", g.before.gt(0) & g.after.gt(0) & ~hit),
        ]:
            a.panel(
                g[mask],
                name,
                arm,
                "anchor",
                ["routed", "balanced"],
                ["case_id"],
                None,
                "rmse",
                "posthoc",
                save=False,
            )
        rows.append(
            g[
                TEAM
                + [
                    "player_id",
                    "arrival",
                    "case_id",
                    "actual",
                    "anchor",
                    "hurdle",
                    "projected",
                    "routed",
                    "balanced",
                    "feasible",
                ]
            ]
        )
    pd.concat(rows).to_parquet(B / "routing_cases.parquet", index=False)
    a.finish().to_csv(B / "routing.csv", index=False)


if __name__ == "__main__":
    run()
