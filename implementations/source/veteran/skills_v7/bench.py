"""Walk-forward correction and matched archived comparisons."""

import numpy as np
import pandas as pd
from veteran.validation.score import Scores, holm
from veteran.skills_v2.learner import fit
from .base import TEAM, L, PLAN, B, V6, require, frame
from .features import ALL, J, K, profiles, KEY

MODELS = {
    "ability": J,
    "role": K,
    "joint": ALL,
    "shuffle": ALL,
    "point_only": ["j_score"],
    "minutes_only": ["k_time"],
}


def refs(v):
    out = dict(zip(v.scope, v.reference))
    out.update(V5="v5_ensemble", V5joint="v5_joint", V6="v6_joint")
    return out


def project(g, cols, base, weight, loss, target, shuffle=False):
    pred, used, end = fit(g, cols, base, PLAN, weight, shuffle)
    if loss == "binomial":
        pred[used] = np.clip(pred[used], 0.001, 0.999)
    if target in [
        "actual_min",
        "actual_pra",
        "actual_stocks",
        "rotation",
        "removal",
        "expansion",
        "role_volume",
        "relocation",
    ]:
        pred[used] = np.maximum(pred[used], 0)
    require(
        end[used].lt(g.cutoff[used]).all() and not used[g.season == 2018].any(),
        "training",
    )
    require(np.array_equal(pred[~used], g.loc[~used, base]), "fallback")
    return pred, used, end


def score(a, g, target, panel, refmap, weight, loss, save=True, models=None):
    for scope, ref in refmap.items():
        cols = [
            "v7_" + k
            for k in (models or (MODELS if scope == "incumbent" else ["joint"]))
        ]
        i = len(a.results)
        j = len(a.folds)
        a.panel(
            g,
            target,
            panel,
            ref,
            cols,
            ["case_id"],
            weight,
            loss,
            scope,
            save=save and scope == "incumbent",
        )
        for row in a.results[i:]:
            row["model"] = scope + "." + row["model"]
        for k in range(j, len(a.folds)):
            row = list(a.folds[k])
            row[2] = scope + "." + row[2]
            a.folds[k] = row


def main():
    B.mkdir(exist_ok=True)
    a = Scores(B, PLAN)
    history = pd.read_csv(V6 / "comparisons.csv")
    p = profiles()
    for path in sorted((V6 / "cases").glob("*.parquet")):
        target, panel = path.stem.split("__")
        v = history[
            (history.target == target)
            & (history.panel == panel)
            & history.model.str.endswith(".v6_joint")
        ]
        refmap = refs(v)
        base = refmap["incumbent"]
        weight = v.weight.iloc[0]
        weight = None if weight == "case" else weight
        loss = v.loss.iloc[0]
        g = pd.read_parquet(path)
        g["case_id"] = np.arange(len(g))
        if target in ["unseen", "opponent"]:
            keys = ["game_id", "team"] + (L[:5] if target == "unseen" else [])
            g = g.merge(
                frame(target + "_" + panel), on=keys, how="left", validate="1:1"
            )
            require(g.t_points.notna().all(), "match")
        elif "player_id" in g:
            g = g.merge(p, on=KEY, how="left", validate="m:1")
            require(
                (g.state_clock.isna() | (g.state_clock < g.cutoff)).all(),
                "state cutoff",
            )
        else:
            g = g.merge(frame("teams"), on=TEAM, how="left", validate="1:1")
        require(
            g.case_id.eq(np.arange(len(g))).all()
            and (g.snapshot <= g.cutoff).all()
            and (g.label_at > g.cutoff).all(),
            "identity",
        )
        for k, cols in MODELS.items():
            pred, used, end = project(
                g, cols, base, weight, loss, target, k == "shuffle"
            )
            g["v7_" + k] = pred
            a.support.append([panel, target, k, len(g), used.sum()])
            if k == "joint":
                g["v7_through"] = end
                g["v7_used"] = used
        a.clock(g, path.stem)
        i = len(a.results)
        score(a, g, target, panel, refmap, weight, loss)
        for row in a.results[i:]:
            if row["scope"] in v.scope.values:
                require(
                    np.isclose(
                        row["base"],
                        v.set_index("scope").loc[row["scope"], "base"],
                        rtol=1e-8,
                    ),
                    "reference",
                )
        print(path.stem, len(g), flush=True)
    z = a.finish()
    primary = z[
        z.target.isin(PLAN["primary"])
        & z.panel.isin(["strict", "strict_subset"])
        & z.scope.isin(["incumbent", "V1", "V2", "V3", "V4", "V5", "V6"])
        & z.model.str.endswith(".v7_joint")
    ].copy()
    require(len(primary) == 63, "primary")
    primary["adjusted"] = holm(primary.p_flip)
    primary["relative"] = -primary.delta / primary.base
    primary["practical"] = primary.relative >= 0.005
    primary.to_csv(B / "primary.csv", index=False)
    print(len(z), len(a.aliases))


if __name__ == "__main__":
    main()
