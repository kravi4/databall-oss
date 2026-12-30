"""Estimate shooting transfer using only earlier closed acquisition windows."""

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from warehouse.build import DB
from .benchmark import ROOT, KEY

RESULTS = ROOT / "results"
BASIC = ["prior_fg", "three_share", "old_fga", "load_change", "p_start", "net_rapm"]
ENV = [
    "pace_change",
    "spacing_change",
    "creation_change",
    "offense_change",
    "spacing_role",
]


def load():
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set threads=4;set timezone='UTC';set memory_limit='3GB'")
        for f in ["features", "opportunity", "value"]:
            db.execute((ROOT / (f + ".sql")).read_text())
        x, cost = [
            db.sql(f"select * from {table} order by all").df()
            for table in ("transfer_rows", "cost_legs")
        ]
    players = pd.read_csv(
        RESULTS / "integrated_players.csv", parse_dates=["move_date", "cutoff"]
    )
    cols = KEY + [
        "arm",
        "player_id",
        "season",
        "player",
        "cutoff",
        "workload",
        "origin_n",
        "p_start",
        "allocated_min",
        "net_rapm",
        "expected_min",
    ]
    x = x.merge(players[cols], on=KEY + ["arm", "player_id"], validate="one_to_one")
    if (
        len(x) != 930
        or not (x.source_at < x.cutoff).all()
        or not (x.label_at > x.cutoff).all()
        or not x.games.eq(25).all()
    ):
        raise ValueError("Transfer coverage or clock failed")
    x["prior_fg"] = (x.old_fgm + 46) / (x.old_fga + 100)
    x["three_share"] = (x.old_three + 16) / (x.old_fga + 50)
    x["load_change"] = x.allocated_min - x.workload
    x["spacing_role"] = x.spacing_change * (x.three_share - 0.32)
    x["prior_volume"] = x.old_fga / x.origin_n
    x["role_volume"] = x.allocated_min * (x.old_fga + 12) / (x.old_minutes + 36)
    return x, cost


def transfer(x):
    rows = []
    for (arm, year), test in x.groupby(["arm", "season"]):
        test = test.copy()
        train = x[(x.arm == arm) & (x.season < year) & (x.label_at < test.cutoff.min())]
        test["last_fit_label"] = train.label_at.max()
        for name, cols in [("role", BASIC), ("translated", BASIC + ENV)]:
            test[name + "_fg"] = test.prior_fg
            test[name + "_fga"] = test.role_volume
            if train.empty:
                continue
            for kind in ("fg", "fga"):
                t = train[train.attempts > 0] if kind == "fg" else train
                scale = StandardScaler().fit(t[cols])
                y = (
                    t.made / t.attempts - t.prior_fg
                    if kind == "fg"
                    else t.attempts / 25 - t.role_volume
                )
                model = Ridge(alpha=len(t)).fit(scale.transform(t[cols]), y)
                col = name + "_" + kind
                test[col] += model.predict(scale.transform(test[cols]))
                test[col] = (
                    test[col].clip(0.05, 0.95)
                    if kind == "fg"
                    else test[col].clip(0, 35)
                )
        test["shooting_shift"] = (
            100
            * (test.translated_fg - test.prior_fg)
            * test.translated_fga
            * (2 + test.three_share)
            / test.destination_pace
        )
        test["usage_shift"] = test.translated_fga - test.role_volume
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def score_transfer(x):
    rows = []
    for arm, p in x[x.season >= 2018].groupby("arm"):
        shots = p[p.attempts > 0]
        for name, fg, volume in [
            ("persistence", "prior_fg", "prior_volume"),
            ("role", "role_fg", "role_fga"),
            ("translated", "translated_fg", "translated_fga"),
        ]:
            q = shots[fg]
            loss = (
                -(shots.made * np.log(q) + (shots.attempts - shots.made) * np.log1p(-q))
                / shots.attempts
            )
            rows.append(
                dict(
                    arm=arm,
                    model=name,
                    arrivals=len(p),
                    shooters=len(shots),
                    fg_logloss=loss.mean(),
                    fga_mae=(p[volume] - p.attempts / 25).abs().mean(),
                )
            )
    return pd.DataFrame(rows)
