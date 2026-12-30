"""Walk-forward correction and matched archived comparisons."""

import numpy as np
import pandas as pd
from veteran.validation.score import Scores, holm
from veteran.skills_v2.learner import fit
from .base import TEAM, L, PLAN, B, V12, require, read, KEY, ALL, T, U, V

MODELS = dict(
    missing=["missing13"],
    defense=T,
    opportunity=U,
    economic=V,
    def_role=T + U,
    def_risk=T + V,
    role_risk=U + V,
    joint=ALL,
    shuffle=ALL,
)


def refs(v):
    out = dict(zip(v.scope, v.reference))
    out.update(
        V5="v5_ensemble",
        V5joint="v5_joint",
        V6="v6_joint",
        V7="v7_joint",
        V8="v8_joint",
        V9="v9_joint",
        V10="v10_joint",
        V11="v11_joint",
        V12="v12_joint",
    )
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
            "v13_" + k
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
            save=False,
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
    history = pd.read_csv(V12 / "comparisons.csv")
    p = read("profiles")[KEY + ALL]
    for path in sorted((V12 / "cases").glob("*.parquet")):
        target, panel = path.stem.split("__")
        v = history[
            (history.target == target)
            & (history.panel == panel)
            & history.model.str.endswith(".v12_joint")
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
            g = g.merge(read(target + "_" + panel), on=keys, how="left", validate="1:1")
            require(g.off13.notna().all(), "match")
        elif "player_id" in g:
            g = g.merge(p, on=KEY, how="left", validate="m:1")
            require(
                (
                    pd.to_datetime((g.season - 1).astype(str) + "-06-01", utc=True)
                    < g.cutoff
                ).all(),
                "state cutoff",
            )
        else:
            g = g.merge(read("team"), on=TEAM, how="left", validate="1:1")
        require(
            g.case_id.eq(np.arange(len(g))).all()
            and (g.snapshot <= g.cutoff).all()
            and (g.label_at > g.cutoff).all(),
            "identity",
        )
        g["missing13"] = g[ALL].isna().sum(axis=1)
        for k, cols in MODELS.items():
            pred, used, end = project(
                g, cols, base, weight, loss, target, k == "shuffle"
            )
            g["v13_" + k] = pred
            a.support.append([panel, target, k, len(g), used.sum()])
            if k == "joint":
                g["v13_through"] = end
                g["v13_used"] = used
        from .base import save

        save(
            g[
                ["case_id"]
                + ALL
                + ["missing13"]
                + [c for c in g if c.startswith("v13_")]
            ],
            "cases/" + path.stem,
        )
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
        & z.scope.isin(
            [
                "incumbent",
                "V1",
                "V2",
                "V3",
                "V4",
                "V5",
                "V6",
                "V7",
                "V8",
                "V9",
                "V10",
                "V11",
                "V12",
            ]
        )
        & z.model.str.endswith(".v13_joint")
    ].copy()
    require(len(primary) == 117, "primary")
    primary["adjusted"] = holm(primary.p_flip)
    primary["relative"] = -primary.delta / primary.base
    primary["practical"] = primary.relative >= 0.005
    primary.to_csv(B / "primary.csv", index=False)
    print(len(z), len(a.aliases))


if __name__ == "__main__":
    main()
