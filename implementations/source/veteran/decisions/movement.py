"""Estimate observed player movement. Unseen proposals are not rejections."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from ..impact import rapm, read
from ..expansion.population import RESULTS
from ..cba.rules import S

KEY = ["season", "arm", "team_id"]
PK = KEY + ["player_id"]


def players():
    p = pd.read_csv(
        RESULTS / "league_players.csv",
        usecols=PK
        + "mpg production forecast age_input growth injury exit_risk".split(),
    )
    games = read("matchups")
    frames = []
    for (year, arm), g in p.groupby(["season", "arm"]):
        cutoff = pd.Timestamp(year=year, month=2, day=1, tz="UTC")
        mask = (games.season.between(year - 1, year)) & (games.available_at < cutoff)
        if arm == "strict":
            mask &= games.trusted
        z = rapm(games[mask])
        part = g.join(z, on="player_id")
        part["last_game"] = games.loc[mask, "available_at"].max()
        frames.append(part)
    p = pd.concat(frames).fillna({"off": 0, "defense": 0, "exit_risk": 0.15})
    p["impact"] = (p.off + p.defense) * p.mpg.clip(0, 38) / 48
    a = pd.read_csv(RESULTS / "franchise_players.csv", usecols=PK + ["usd"])
    p = p.merge(a, how="left", on=PK, validate="one_to_one")
    p.loc[
        (p.player_id == 202708) & (p.season == 2015) & (p.team_id == 1610612748), "usd"
    ] = 2038206
    p["missing"] = p.usd.isna()
    p["salary"] = p.usd.fillna(0) / p.season.map({y: s["cap"] for y, s in S.items()})
    return p


def fit(train, test, features):
    if train.moved.nunique() < 2:
        return np.full(len(test), 0.05)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    return model.fit(train[features], train.moved).predict_proba(test[features])[:, 1]


@threadpool_limits.wrap(limits=1)
def run():
    p = players()
    states = pd.read_csv(
        RESULTS / "league_odds.csv", usecols=KEY + ["playoff", "pressure", "top_four"]
    )
    p = p.merge(states, on=KEY, validate="many_to_one")
    p["pressure"] = p.pressure.fillna(1.0)
    legs = pd.read_csv(RESULTS / "franchise_legs.csv", parse_dates=["day"]).dropna(
        subset=["player_id"]
    )
    legs["season"] = legs.day.dt.year
    age = (legs.day - pd.to_datetime(legs.season.astype(str) + "-02-01")).dt.days
    labels = (
        legs[age.between(0, 59)]
        .rename(columns={"src": "team_id"})[["season", "team_id", "player_id"]]
        .drop_duplicates()
    )
    p = p.merge(
        labels.assign(moved=1),
        how="left",
        on=["season", "team_id", "player_id"],
        validate="many_to_one",
    ).fillna({"moved": 0})
    basic = ["mpg", "age_input", "salary", "missing"]
    p["injury_missing"] = p.injury.isna()
    p["injury"] = p.injury.fillna(0)
    full = basic + [
        "injury_missing",
        "injury",
        "impact",
        "growth",
        "pressure",
        "playoff",
        "top_four",
        "exit_risk",
    ]
    parts = []
    for (y, arm), g in p.groupby(["season", "arm"]):
        train = p[(p.arm == arm) & (p.season < y)]
        x = g.copy()
        x["trained_through"] = train.season.max()
        x["prior"] = train.moved.mean() if len(train) else 0.05
        x["basic"] = fit(train, x, basic)
        x["move_rate"] = fit(train, x, full)
        parts.append(x)
    x = pd.concat(parts)
    rows = []
    for arm, g in x[x.season >= 2018].groupby("arm"):
        for method in ["prior", "basic", "move_rate"]:
            rows.append(
                [
                    arm,
                    method,
                    len(g),
                    g.moved.sum(),
                    np.mean((g.moved - g[method]) ** 2),
                    roc_auc_score(g.moved, g[method]),
                    average_precision_score(g.moved, g[method]),
                ]
            )
    pd.DataFrame(
        rows, columns="arm method n moves brier auc average_precision".split()
    ).to_csv(RESULTS / "decision_movement_metrics.csv", index=False)
    x.to_csv(RESULTS / "decision_players.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
