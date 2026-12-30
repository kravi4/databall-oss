"""Fixed variants and an expanding-window inner tournament over archived out-of-fold losses."""

import numpy as np
import pandas as pd
from veteran.skills_v2.learner import fit
from veteran.skills.benchmark import TEAM, KEY
from veteran.skills_v2.build import BASE
from .impact import REPS, RAPM
from .state import require

SIGNALS = ["filtered", "impact_sd", *RAPM, *REPS]
VARIANTS = {m: [m] for m in SIGNALS if m != "impact_sd"}
VARIANTS.update(
    embedding_stack=REPS,
    joint=["filtered", "impact_sd", "dynamic_rapm", *REPS],
    permuted=["filtered", "impact_sd", "dynamic_rapm", *REPS],
)
TUNE = ["filtered", "dynamic_rapm", "embedding_stack", "joint", "decayed"]


def rotation(p):
    r = pd.read_parquet(BASE / "veteran/nbafeeds/baseline/rotation.parquet").merge(
        p, on=KEY, how="left", validate="m:1"
    )
    r.move_date = pd.to_datetime(r.move_date, utc=True)
    w = (r.after - r.before) / 48
    by = [r[k] for k in TEAM]
    amount = w.abs().groupby(by).sum()
    output = {}
    for m in SIGNALS:
        cover = w.abs().where(r[m].notna(), 0).groupby(by).sum()
        output[m] = (
            (w * r[m])
            .groupby(by)
            .sum()
            .where((amount > 1e-8) & (cover >= amount * 0.5))
        )
    return (
        pd.DataFrame(output)
        .join(
            r.groupby(TEAM).agg(
                latest=("latest", "max"), team_stamp=("snapshot", "max")
            )
        )
        .reset_index()
    )


def nested(g, candidates, loss, weight, plan):
    years = g.season.to_numpy()
    out = np.zeros(len(g))
    used = np.zeros(len(g), bool)
    end = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns, UTC]")
    y = g.actual.to_numpy()[:, None]
    predictions = np.column_stack([v[0] for v in candidates.values()])
    if loss == "mae":
        cost = abs(y - predictions)
    elif loss == "binomial":
        cost = -y * np.log(predictions) - (1 - y) * np.log1p(-predictions)
    else:
        cost = (y - predictions) ** 2
    w = g[weight].to_numpy() if weight else np.ones(len(g))
    choices = []
    for year in np.unique(years):
        use = years == year
        cut = g.cutoff[use].min()
        hist = (
            (years < year)
            & (years > plan["first_test"])
            & (g.label_at < cut).to_numpy()
        )
        seasons = len(np.unique(years[hist]))
        choice = "joint@1.0"
        if seasons >= plan["minimum_inner_seasons"]:
            i = np.argmin(np.average(cost[hist], weights=w[hist], axis=0))
            choice = list(candidates)[i]
        pred, changed, clock = candidates[choice]
        out[use] = pred[use]
        used[use] = changed[use]
        end.loc[use] = clock[use]
        last = g.label_at[hist].max()
        choices.append([year, choice, seasons, hist.sum(), last, cut])
        require(pd.isna(last) or last < cut, "selector clock")
    return (out, used, end), choices


def forecast(g, ref, target, loss, weight, plan):
    values = {}
    candidates = {}
    for m, cols in VARIANTS.items():
        for penalty in plan["penalties"] if m in TUNE else [1.0]:
            pred, used, end = fit(
                g,
                cols,
                ref,
                dict(plan, regularization=penalty),
                weight,
                m == "permuted",
            )
            if loss == "binomial":
                pred[used] = np.clip(pred[used], 0.001, 0.999)
            if target in ["actual_min", "actual_stocks", "actual_pra", "role_volume"]:
                pred[used] = np.maximum(pred[used], 0)
            if penalty == 1.0:
                values[m] = (pred, used, end)
            if m in TUNE:
                candidates[f"{m}@{penalty}"] = (pred, used, end)
    values["nested"], choices = nested(g, candidates, loss, weight, plan)
    support = []
    for m, (p, use, end) in values.items():
        require(
            not use[g.season == 2018].any()
            and np.array_equal(p[~use], g.loc[~use, ref].to_numpy()),
            "fallback",
        )
        require(end[use].lt(g.cutoff[use]).all(), "correction chronology")
        g["v4_" + m] = p
        g[m + "_used"] = use
        g[m + "_through"] = end
        support.append([m, len(g), int(use.sum()), int((p != g[ref]).sum())])
    return g, choices, support
