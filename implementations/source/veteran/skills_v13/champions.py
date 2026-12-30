"""Refit only against the winner among prior closed forecasts, never a future leaderboard."""

import pandas as pd
import numpy as np
from .base import cases, B, OUT, PLAN, require
from .bench import project, ALL
from veteran.validation.score import Scores


def run():
    loc = OUT / "champions"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    z = pd.read_csv(B / "comparisons.csv")
    log = []
    for row in z[z.model == "incumbent.v13_joint"].itertuples():
        g = cases(row.target + "__" + row.panel)
        v = z[(z.target == row.target) & (z.panel == row.panel)]
        cols = list(
            dict.fromkeys(
                [
                    row.reference,
                    *v.loc[~v.scope.str.startswith("single"), "reference"],
                    "v5_constraints",
                    "v5_pair",
                    "v5_attention",
                    "v5_graph",
                    "v5_sets",
                    "v7_role",
                    "v7_ability",
                    "v8_ability",
                    "v8_environment",
                    "v6_tactical",
                    "v6_environment",
                    "v6_precision",
                ]
            )
        )
        w = None if row.weight == "case" else row.weight
        g["champion"] = g[row.reference]
        for y in sorted(g.season.unique())[1:]:
            select = g.season == y
            t = g[(g.season < y) & (g.label_at < g.loc[select, "cutoff"].min())]
            if len(t) < 30:
                continue
            pred = t[cols].to_numpy()
            u = t.actual.to_numpy()[:, None]
            loss = (u - pred) ** 2
            if row.loss == "binomial":
                loss = -u * np.log(pred) - (1 - u) * np.log1p(-pred)
            if row.loss == "mae":
                loss = abs(u - pred)
            champ = cols[
                np.argmin(np.average(loss, axis=0, weights=None if w is None else t[w]))
            ]
            g.loc[select, "champion"] = g.loc[select, champ]
            log.append(
                [
                    row.target,
                    row.panel,
                    y,
                    champ,
                    len(t),
                    t.label_at.max(),
                    g.loc[select, "cutoff"].min(),
                ]
            )
        g["enhanced"] = project(g, ALL, "champion", w, row.loss, row.target)[0]
        g[["case_id", "champion", "enhanced"]].to_parquet(
            B / f"selector_{row.target}__{row.panel}.parquet", index=False
        )
        a.panel(
            g,
            row.target,
            row.panel,
            "champion",
            ["enhanced", "v13_joint"],
            ["case_id"],
            w,
            row.loss,
            "past_winner",
            save=False,
        )
    result = a.finish()
    require(len(result) + len(a.aliases) == 158, "history")
    result.to_csv(B / "adaptive.csv", index=False)
    pd.DataFrame(
        log, columns="target panel season forecast n through cutoff".split()
    ).to_csv(B / "selection.csv", index=False)


if __name__ == "__main__":
    run()
