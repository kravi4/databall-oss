"""Cross-fitted participation, starting and playing-time forecasts for trade arrivals."""

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from warehouse.build import DB
from .benchmark import ROOT
from .simulate import KEYS

PLAYER = KEYS + ["player_id"]
BASIC = [
    "workload",
    "play_rate",
    "recent_rate",
    "recent_load",
    "days_absent",
    "experience",
    "start_rate",
    "report_seen",
    "out_rate",
    "recent_out",
    "net_rapm",
    "incoming",
    "incoming_min",
    "net_min",
    "rolling_net",
    "rotation_prior",
]


def inputs(sample):
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set threads=4;set timezone='UTC';set memory_limit='3GB'")
        for f in ["features.sql", "opportunity.sql"]:
            db.execute((ROOT / f).read_text())
        x, labels, calendar = [
            db.sql(f"select * from {name} order by all").df()
            for name in ("opportunity_inputs", "player_targets", "calendar")
        ]
    x = x.merge(
        labels, on=["move_date", "team_id", "player_id"], validate="many_to_one"
    )
    # Only pre-trade columns from earlier model artifacts.
    p = pd.read_csv(
        ROOT / "results/trade_profiles.csv", parse_dates=["move_date"]
    ).rename(columns={"to_team_id": "team_id"})
    m = pd.read_csv(
        ROOT / "results/rotation_minutes.csv", parse_dates=["move_date"]
    ).rename(columns={"after": "rotation_prior"})
    x = x.merge(p[PLAYER + ["net_rapm"]], on=PLAYER, validate="one_to_one").merge(
        m[PLAYER + ["rotation_prior"]], on=PLAYER, validate="one_to_one"
    )
    x = x.merge(
        sample[KEYS + ["incoming", "incoming_min", "net_min", "rolling_net"]],
        on=KEYS,
        validate="many_to_one",
    )
    if (
        len(x) != 930
        or (x.horizon != 25).any()
        or (x.history_at >= x.cutoff).any()
        or (x.report_at >= x.cutoff).any()
        or (x.closed_at <= x.cutoff).any()
        or (x.started_n > x.played_n).any()
        or not np.allclose(x.actual_min * 25, x.starter_total + x.bench_total)
    ):
        raise ValueError("Incomplete or non-temporal player history")
    x["play_rate"] = x.appearances / x.origin_n
    x["start_rate"] = x.starts / x.appearances.clip(lower=1)
    x["recent_rate"] = x.recent_games / x.origin_n.clip(upper=5)
    x["report_seen"] = (x.notices > 0).astype(int)
    x["out_rate"] = x.out_count / x.notices.clip(lower=1)
    x["experience"] = np.log1p(x.prior_games)
    x["appeared"] = (x.played_n > 0).astype(int)
    x["bench_n"] = x.played_n - x.started_n
    x["prior_mpg"] = x.workload / x.play_rate.clip(lower=0.01)
    return x, calendar


def fraction(train, test, positive, total):
    # Aggregate binomial responses, downweight repeated games for one player.
    active = total > 0
    scale = StandardScaler().fit(train.loc[active, BASIC])
    z = scale.transform(train.loc[active, BASIC])
    size = total[active]
    share = positive[active] / size
    w = np.sqrt(size)
    weights = np.r_[w * share, w * (1 - share)]
    if share.sum() == 0 or (share == 1).all():
        return np.full(len(test), (positive.sum() + 1) / (total.sum() + 2))
    clf = LogisticRegression(C=0.06, max_iter=500)
    clf.fit(np.vstack([z, z]), np.repeat([1, 0], len(z)), sample_weight=weights)
    return clf.predict_proba(scale.transform(test[BASIC]))[:, 1]


def minutes_model(train, test, count, target):
    subset = train[train[count] > 0]
    scale = StandardScaler().fit(subset[BASIC])
    model = Ridge(alpha=len(subset))
    model.fit(
        scale.transform(subset[BASIC]),
        subset[target] / subset[count],
        sample_weight=np.sqrt(subset[count]),
    )
    return model.predict(scale.transform(test[BASIC])).clip(0, 42)


def forecast(x):
    results = []
    for (arm, year), test in x.groupby(["arm", "season"]):
        test = test.copy()
        train = x[
            (x.arm == arm) & (x.season < year) & (x.closed_at < test.cutoff.min())
        ]
        test["training_n"] = len(train)
        test["trained_through"] = train.closed_at.max()
        if train.empty:
            # Warm-start proxies only. No 2015 rows are scored.
            test["p_any"] = 1.0
            test["p_active"] = test.play_rate
            test["p_start"] = test.start_rate
            test["starter_mpg"] = test["bench_mpg"] = test.prior_mpg
            test["base_any"] = 1.0
        else:
            test["base_any"] = train.appeared.mean()
            test["p_any"] = fraction(train, test, train.appeared, train.horizon * 0 + 1)
            test["p_active"] = fraction(
                train, test, train.played_n, train.horizon * train.appeared
            )
            test["p_start"] = fraction(train, test, train.started_n, train.played_n)
            test["starter_mpg"] = minutes_model(
                train, test, "started_n", "starter_total"
            )
            test["bench_mpg"] = minutes_model(train, test, "bench_n", "bench_total")
        test["p_game"] = test.p_any * test.p_active
        test["mpg"] = (
            test.p_start * test.starter_mpg + (1 - test.p_start) * test.bench_mpg
        )
        test["expected_min"] = test.p_game * test.mpg
        test["expected_starts"] = 25 * test.p_game * test.p_start
        test["availability_min"] = test.p_game * test.prior_mpg
        results.append(test)
    return pd.concat(results, ignore_index=True)


def player_scores(pred):
    rows = []
    for arm, p in pred[pred.season >= 2018].groupby("arm"):

        def brier(prob):
            return (
                p.played_n * (1 - prob) ** 2 + (25 - p.played_n) * prob**2
            ).sum() / (25 * len(p))

        def start(prob):
            return (
                p.started_n * (1 - prob) ** 2 + p.bench_n * prob**2
            ).sum() / p.played_n.sum()

        rows.append(
            dict(
                arm=arm,
                n=len(p),
                zero=(p.appeared == 0).sum(),
                prior_any_brier=((p.appeared - p.base_any) ** 2).mean(),
                any_brier=((p.appeared - p.p_any) ** 2).mean(),
                prior_game_brier=brier(p.play_rate),
                game_brier=brier(p.p_game),
                prior_start_brier=start(p.start_rate),
                start_brier=start(p.p_start),
                **{
                    key + "_mae": (p[key] - p.actual_min).abs().mean()
                    for key in [
                        "workload",
                        "rotation_prior",
                        "expected_min",
                        "allocated_min",
                    ]
                },
            )
        )
    return pd.DataFrame(rows)
