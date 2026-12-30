"""Specialized scoring for shooting, retrieval, ranking and one-season spatial evidence."""

import pandas as pd
import numpy as np
from .panels import TEAM
from .snapshot import require


def additional(a):
    values = a.csv("value_players").query("season>=2018")
    for arm, g in values.groupby("arm"):
        a.panel(
            g.assign(actual=g.attempts / 25),
            "role_volume",
            arm,
            "role_fga",
            ["prior_volume", "translated_fga"],
            TEAM + ["player_id"],
            loss="mae",
        )
        x = g[g.attempts > 0].copy()
        x["actual"] = x.made / x.attempts
        a.panel(
            x,
            "role_shooting",
            arm,
            "role_fg",
            ["prior_fg", "translated_fg"],
            TEAM + ["player_id"],
            loss="binomial",
        )
    g = a.csv("projection_rankings").query("season>=2018")
    for arm, x in g.groupby("arm"):
        a.panel(
            x.assign(actual=x.actual_rank),
            "replacement_edge_rank",
            arm,
            "blend_rank",
            ["fit_rank", "adjusted_rank"],
            TEAM + ["player_id"],
            loss="mae",
            scope="rank_error",
        )
    ranks = a.csv("intel_ranks").query("season>=2018")
    ranks["retained"] = ranks["rank"].notna()
    ranks["top1000"] = ranks["rank"] <= 1000
    ranks.groupby(["arm", "season", "method"]).agg(
        trades=("trade_id", "size"),
        feasible=("possible", "sum"),
        retained=("retained", "sum"),
        top1000=("top1000", "sum"),
    ).to_csv(a.out / "retrieval.csv")
    # Preserve the original denominator, including inaccessible or unranked trades.
    for arm, x in ranks.groupby("arm"):
        for target in ["retained", "top1000"]:
            w = x.pivot(index=["trade_id", "season"], columns="method", values=target)
            require(not w.isna().any().any(), "inconsistent rank cohorts")
            a.panel(
                w.astype(float).assign(actual=1.0).reset_index(),
                "retrieval_" + target,
                arm,
                "previous",
                w.columns,
                ["trade_id", "season"],
                loss="mae",
                scope="miss_rate",
            )
    rows = []
    shots = a.csv("shotvalue/results/sportvu_shots")
    for arm, x in shots.groupby("arm"):
        require(not x.duplicated(["game_id", "action_id"]).any(), "shot key")
        errors = (
            x[["chance", "geometry", "plus_quality", "plus_gravity"]].sub(
                x.made.astype(float), axis=0
            )
            ** 2
        )
        totals = errors.groupby(x.game_id).sum()
        counts = x.groupby("game_id").size().reindex(totals.index)
        rng = np.random.default_rng(a.plan["seed"])
        draws = rng.multinomial(
            len(counts), np.full(len(counts), 1 / len(counts)), size=a.plan["bootstrap"]
        )
        for name in totals:
            diff = totals[name] - totals.plus_quality
            lo, hi = np.quantile(
                (draws @ diff.to_numpy()) / (draws @ counts.to_numpy()), [0.025, 0.975]
            )
            rows.append(
                [
                    arm,
                    name,
                    len(counts),
                    len(x),
                    totals[name].sum() / len(x),
                    diff.sum() / len(x),
                    lo,
                    hi,
                ]
            )
    pd.DataFrame(
        rows,
        columns="panel model games attempts brier delta_vs_quality low high".split(),
    ).to_csv(a.out / "spatial.csv", index=False)
