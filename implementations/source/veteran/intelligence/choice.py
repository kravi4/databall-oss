"""Conditional logit estimates revealed destination utility across 29 alternative clubs."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits
from .prepare import HERE
from ..market.build import read, RESULTS

FIELDS = "strength star_share boards creation veteran_fit youth_fit summer_strength seller_strength need_ast need_reb gap activity links".split()


def fit(past):
    X = past[FIELDS].to_numpy(float).reshape(-1, 29, len(FIELDS))
    if len(X) == 0:
        return np.zeros(len(FIELDS))
    X = X - X.mean(1, keepdims=True)
    scale = X.std(axis=(0, 1)).clip(0.0001)
    X /= scale
    labels = past.chosen.to_numpy().reshape(-1, 29)

    def loss(b):
        logits = X @ b
        val = logsumexp(logits, axis=1).sum() - (logits * labels).sum() + 10 * (b @ b)
        grad = (
            X.reshape(-1, len(b)).T @ (softmax(logits, axis=1) - labels).ravel()
            + 20 * b
        )
        return val, grad

    result = minimize(loss, np.zeros(len(FIELDS)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def options():
    v = read("intel_value")
    x = v[v.player_id.notna()][
        [
            "day",
            "leg",
            "trade_id",
            "arm",
            "phase",
            "player_id",
            "season",
            "src",
            "dst",
            "pra",
            "assists",
            "rebounds",
            "origin_strength",
            "rights",
            "slot",
        ]
    ].copy()
    x.day = pd.to_datetime(x.day, utc=True).dt.tz_localize(None)
    offices = read("market_offices")[["season", "arm", "team_id", "abbr"]]
    x = x.merge(offices, on=["season", "arm"]).query("team_id!=src")
    state = pd.read_parquet(RESULTS / "intel_states.parquet")
    x = x.merge(state, on=["day", "team_id", "arm"], how="left", validate="many_to_one")
    x["chosen"] = x.team_id.eq(x.dst).astype(int)
    x["veteran_fit"] = x.pra * x.strength
    x["youth_fit"] = x.strength * x.rights * (61 - x.slot)
    x["summer_strength"] = x.strength * x.phase.isin(["offseason", "draft"])
    x["seller_strength"] = x.origin_strength * x.strength
    x["need_ast"] = x.assists * x.creation
    x["need_reb"] = x.rebounds * x.boards
    x["gap"] = abs(x.strength - x.origin_strength)
    # Historical counterparty links count distinct transactions through the prior season.
    legs = read("franchise_legs").merge(
        read("intel_deals")[["trade_id", "season"]], on="trade_id"
    )
    blocks = []
    for y, g in x.groupby("season"):
        past = legs[legs.season.between(y - 3, y - 1)]
        g = g.copy()
        g["activity"] = g.team_id.map(past.groupby("dst").trade_id.nunique())
        links = (
            past.groupby(["src", "dst"])
            .trade_id.nunique()
            .rename("links")
            .reset_index()
            .rename(columns={"dst": "team_id"})
        )
        blocks.append(
            g.merge(links, on=["src", "team_id"], how="left", validate="many_to_one")
        )
    x = pd.concat(blocks, ignore_index=True)
    x[FIELDS] = x[FIELDS].fillna(0)
    x["named"] = False
    for r in (
        pd.read_csv(HERE / "signals.csv", parse_dates=["reported"])
        .dropna(subset=["teams"])
        .itertuples()
    ):
        use = (
            x.player_id.eq(r.player_id)
            & (x.day - r.reported).dt.days.between(1, 180)
            & x.abbr.isin(r.teams.split("|"))
        )
        x.loc[use, "named"] = True
    x = x.sort_values(["arm", "season", "leg", "team_id"])
    assert (
        x.groupby(["arm", "leg"]).chosen.sum().eq(1).all()
        and x.groupby(["arm", "leg"]).size().eq(29).all()
    )
    return x


@threadpool_limits.wrap(limits=1)
def run():
    x = options()
    outputs = []
    weights = []
    for (arm, y), g in x.groupby(["arm", "season"]):
        past = x[(x.arm == arm) & (x.season < y)]
        g = g.copy()
        for name, train in [
            ("deadline", past[past.phase.eq("deadline")]),
            ("expanded", past),
        ]:
            w = fit(train)
            weights.append([arm, y, name, len(train) // 29, *w])
            g[name] = g[FIELDS].to_numpy() @ w
        g["news"] = g.expanded + np.log(2) * g.named
        for method in ["deadline", "expanded", "news"]:
            z = g[method].to_numpy().reshape(-1, 29)
            g[method] = softmax(z, axis=1).ravel()
        outputs.append(g)
    pd.DataFrame(
        weights, columns=["arm", "season", "model", "choices"] + FIELDS
    ).to_csv(RESULTS / "intel_weights.csv", index=False)
    out = pd.concat(outputs)
    out[
        [
            "leg",
            "arm",
            "season",
            "trade_id",
            "day",
            "phase",
            "team_id",
            "abbr",
            "player_id",
            "src",
            "chosen",
            "named",
            "deadline",
            "expanded",
            "news",
        ]
    ].to_parquet(RESULTS / "intel_choices.parquet", index=False)
    labels = out[out.chosen == 1][["leg", "arm", "season", "phase"]].copy()
    for method in ["deadline", "expanded", "news"]:
        scores = out[method].to_numpy().reshape(-1, 29)
        truth = out.loc[out.chosen.eq(1), method].to_numpy()
        labels[method + "_loss"] = -np.log(truth)
        above = (scores > truth[:, None]).sum(1)
        ties = (scores == truth[:, None]).sum(1)
        for k in [1, 5]:
            labels[method + str(k)] = np.clip((k - above) / ties, 0, 1)
    labels.to_csv(RESULTS / "intel_choice_scores.csv", index=False)
    held = labels[labels.season >= 2018]
    stats = []
    for arm, g in held.groupby("arm"):
        for phase, z in [("all", g), *g.groupby("phase")]:
            for name in ["deadline", "expanded", "news"]:
                stats.append(
                    [
                        arm,
                        phase,
                        name,
                        len(z),
                        z[name + "_loss"].mean(),
                        z[name + "1"].mean(),
                        z[name + "5"].mean(),
                    ]
                )
    pd.DataFrame(stats, columns="arm phase method n logloss top1 top5".split()).to_csv(
        RESULTS / "intel_choice_metrics.csv", index=False
    )


if __name__ == "__main__":
    run()
