"""Paired comparisons. Archive forecasts and new endpoint refits stay distinct."""

import json
import numpy as np
import pandas as pd
from veteran.validation.run import check
from veteran.validation.score import Scores, holm
from veteran.skills_v2.learner import fit
from .data import HERE, OUT, V4, TEAM, require, ARMS, OLD, LINE
from .model import ALL, HEADS
from .roster import PKEY

PLAN = json.loads((HERE / "plan.json").read_text())
B = OUT / "bench"
MODELS = ALL + ["joint", "permuted"]
FAMILIES = PLAN["primary"]


def project(g, base, weight, loss, target, new=False):
    g = g.copy().reset_index(drop=True)
    definitions = {k: [k] for k in ALL}
    definitions.update(joint=HEADS, permuted=HEADS)
    if new:
        definitions.update({k: [c for c in g if c.startswith(k)] for k in OLD})
    for name, cols in definitions.items():
        pred, used, end = fit(g, cols, base, PLAN, weight, name == "permuted")
        if loss == "binomial":
            pred[used] = np.clip(pred[used], 0.001, 0.999)
        if target in [
            "actual_min",
            "actual_stocks",
            "actual_pra",
            "role_volume",
            "removal",
            "rotation",
            "expansion",
        ]:
            pred[used] = np.maximum(pred[used], 0)
        require(np.array_equal(pred[~used], g.loc[~used, base].to_numpy()), "fallback")
        require(end[used].lt(g.cutoff[used]).all(), "label clock")
        if not new:
            require(not used[g.season == 2018].any(), "cold start")
        key = "refit_" + name if name in OLD else "v5_" + name
        g[key] = pred
        g[key + "_used"] = used
        g[key + "_through"] = end
    return g


def score(a, g, target, panel, refs, keys, weight=None, loss="rmse", save=True):
    require(
        (g.snapshot <= g.cutoff).all() and (g.label_at > g.cutoff).all(),
        "timeline " + target,
    )
    a.clock(g, target + "." + panel)
    for m in MODELS:
        key = "v5_" + m
        a.support.append([panel, target, m, len(g), g[key + "_used"].sum()])
    for scope, (ref, expected) in refs.items():
        start = len(a.results)
        fold = len(a.folds)
        a.panel(
            g,
            target,
            panel,
            ref,
            ["v5_" + k for k in MODELS],
            keys,
            weight,
            loss,
            scope,
            save=save and scope == "incumbent",
        )
        for r in a.results[start:]:
            if expected is not None:
                require(
                    np.isclose(expected, r["base"], atol=1e-9, rtol=1e-8),
                    "anchor " + target + scope,
                )
            r["model"] = scope + "." + r["model"]
        for i in range(fold, len(a.folds)):
            row = list(a.folds[i])
            row[2] = scope + "." + row[2]
            a.folds[i] = row


def finish(a):
    a.calibration = pd.DataFrame(a.calibration).drop_duplicates().values.tolist()
    z = a.finish()
    z["variant"] = z.model.str.split(".").str[-1].str[3:]
    leaders = z[(z.scope == "incumbent") & (z.variant != "permuted")]
    leaders.loc[leaders.groupby(["target", "panel"]).score.idxmin()].rename(
        columns={"model": "best_challenger"}
    ).to_csv(a.out / "leaders.csv", index=False)
    return z


def archived(a):
    player = pd.read_parquet(OUT / "players.parquet")
    team = pd.read_parquet(OUT / "team.parquet")
    anchors = pd.read_csv(V4 / "anchors.csv")
    history = pd.read_csv(V4 / "comparisons.csv").query("scope=='incumbent'")
    refrows = []
    for (target, panel), d in anchors.groupby(["target", "panel"]):
        src = pd.read_parquet(V4 / f"cases/{target}__{panel}.parquet")
        refs = {r.scope: (r.anchor, r.score) for r in d.itertuples()}
        h = history[(history.target == target) & (history.panel == panel)]
        r = h[h.model == "incumbent.v4_joint"].iloc[0]
        refs["V4"] = ("v4_joint", r.score)
        eligible = h[
            ~h.model.str.endswith(("_permuted", "_joint", "_nested", "_stack"))
        ]
        leader = eligible.loc[eligible.score.idxmin()]
        refs["single4"] = (leader.model.split(".")[1], leader.score)
        refrows.extend([[target, panel, k, *v] for k, v in refs.items()])
        weight = None if r.weight == "case" else r.weight
        task = target.removeprefix("prior_")
        isteam = task in ["net_rating", "original_trade"]
        keys = (
            TEAM
            if isteam
            else ["season", "rid"]
            if "rid" in src
            else TEAM + ["player_id"]
        )
        fields = list(
            dict.fromkeys(
                keys
                + TEAM
                + ["released", "cutoff", "label_at", "snapshot", "actual"]
                + [k for k in ["attempts", "player_id"] if k in src]
                + [v[0] for v in refs.values()]
            )
        )
        g = src[fields].merge(
            team if isteam else player,
            on=TEAM if isteam else PKEY,
            how="left",
            validate="1:1" if isteam else "m:1",
        )
        pd.testing.assert_frame_equal(g[fields], src[fields].reset_index(drop=True))
        g = project(g, refs["incumbent"][0], weight, r.loss, task)
        score(a, g, target, panel, refs, keys, weight, r.loss)
        if task == "actual_pra":
            arrivals = g[~g.released].copy()
            require(len(arrivals) == 1675, "incoming")
            score(
                a,
                arrivals,
                "relocation",
                panel,
                {k: (refs[k][0], None) for k in ["incumbent", *OLD]},
                keys,
            )
        print(target, panel, flush=True)
    pd.DataFrame(refrows, columns="target panel scope anchor score".split()).to_csv(
        a.out / "anchors.csv", index=False
    )


def aggregate(g, task):
    a = g[g.unseen if task == "unseen" else g.novel.eq(True)].copy()
    keys = ["game_id", "team"] + (LINE[:5] if task == "unseen" else [])
    numeric = ["actual", "anchor", "supported", *ALL] + [
        k for k in g if k.startswith("V")
    ]
    sums = a[numeric].multiply(a.weight, axis=0)
    sums["weight"] = a.weight
    by = [a[k] for k in keys]
    mean = sums.groupby(by, sort=False).sum()
    mean[numeric] = mean[numeric].div(mean.weight, axis=0)
    meta = a.groupby(keys, sort=False)[
        ["season", "arm", "cutoff", "label_at", "snapshot"]
    ].first()
    h = mean.join(meta).reset_index()
    h["supported"] = h.supported.ge(0.5)
    return h, keys


def new_tasks(a):
    refs = {"incumbent": ("anchor", None), **{k: ("refit_" + k, None) for k in OLD}}
    for arm in ARMS:
        for task in ["rotation", "removal", "expansion", "unseen", "opponent"]:
            if task == "rotation":
                g = pd.read_parquet(OUT / "rotation.parquet").query("arm==@arm").copy()
                keys = TEAM + ["player_id"]
            elif task in ["removal", "expansion"]:
                g = pd.concat(
                    [
                        pd.read_parquet(f)
                        for f in sorted(OUT.glob(f"{task}_{arm}_*.parquet"))
                    ],
                    ignore_index=True,
                )
                keys = ["game_id", "team_id", "player_id"]
            else:
                g, keys = aggregate(pd.read_parquet(OUT / f"games_{arm}.parquet"), task)
            g["released"] = ~g.supported
            g = project(g, "anchor", "weight", "rmse", task, new=True)
            g = g[g.season >= 2018].copy()
            score(a, g, task, arm, refs, keys, "weight")
            print(task, arm, len(g), flush=True)


def main():
    check(V4)
    B.mkdir(exist_ok=False)
    a = Scores(B, PLAN)
    archived(a)
    new_tasks(a)
    z = finish(a)
    require(
        len(z) + len(a.aliases) == (67 * 9 + 12 * 5) * len(MODELS), "missing scores"
    )
    primary = z[
        (z.target.isin(FAMILIES)) & (z.panel == "strict") & (z.variant == "ensemble")
    ].copy()
    require(len(primary) == 30, "family coverage")
    primary["holm_30"] = holm(primary.p_flip)
    primary["practical"] = primary.delta <= -PLAN["practical_fraction"] * primary.base
    primary.to_csv(B / "primary.csv", index=False)
    print(len(z))


if __name__ == "__main__":
    main()
