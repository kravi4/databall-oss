"""February 1 conditional destination choice. No rumor features."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from ..decisions.movement import RESULTS

TIME = ["season", "arm"]
PLAYER = TIME + ["src", "player_id"]
ROUTE = PLAYER + ["dst"]
FEATURES = "pressure young_share attrition playoff title other_conf history pair salary_gap cap_cost experienced impact_fit age_fit source_fit growth_fit".split()


def choices():
    p = pd.read_csv(RESULTS / "decision_players.csv").rename(
        columns={
            "team_id": "src",
            "playoff": "origin_playoff",
            "pressure": "origin_pressure",
        }
    )
    teams = pd.read_csv(
        RESULTS / "league_odds.csv",
        usecols=TIME
        + " team_id conference abbr pressure young_share attrition playoff title".split(),
    ).rename(columns={"team_id": "dst"})
    p = p.merge(
        teams[TIME + ["dst", "conference", "abbr"]].rename(
            columns={"dst": "src", "conference": "origin", "abbr": "seller"}
        ),
        on=TIME + ["src"],
        validate="many_to_one",
    )
    x = p.merge(teams, on=TIME).query("src!=dst").copy()
    legs = pd.read_csv(RESULTS / "franchise_legs.csv", parse_dates=["day"]).dropna(
        subset=["player_id", "src", "dst"]
    )
    legs["season"] = legs.day.dt.year
    offset = (legs.day - pd.to_datetime(legs.season.astype(str) + "-02-01")).dt.days
    targets = (
        legs[offset.between(0, 59)]
        .sort_values(["day", "trade_id"])
        .drop_duplicates(["season", "src", "player_id"])
    )
    x = x.merge(
        targets[["season", "src", "player_id", "dst", "day"]].assign(hit=1),
        how="left",
        validate="many_to_one",
        on=["season", "src", "dst", "player_id"],
    )
    x["hit"] = x.hit.fillna(0)
    np.testing.assert_array_equal(x.groupby(PLAYER).hit.transform("sum"), x.moved)
    chunks = []
    for year, g in x.groupby("season"):
        cutoff = pd.Timestamp(year, 2, 1)
        past = legs[
            legs.day.between(cutoff - pd.DateOffset(years=3), cutoff, inclusive="left")
        ]
        g = g.copy()
        g["history"] = g.dst.map(past.groupby("dst").trade_id.nunique()).fillna(0)
        g = g.join(
            past.groupby(["src", "dst"]).trade_id.nunique().rename("pair"),
            on=["src", "dst"],
        )
        g["pair"] = g.pair.fillna(0)
        chunks.append(g)
    x = pd.concat(chunks, ignore_index=True)
    x["pressure"] = x.pressure.fillna(1)
    x["other_conf"] = (x.origin != x.conference).astype(float)
    salaries = p.loc[~p.missing].groupby(TIME + ["src"]).salary.apply(np.array)
    x["salary_gap"] = 0.0
    for key, g in x.groupby(TIME + ["dst"]):
        values = salaries.get(key, np.array([0.0]))
        x.loc[g.index, "salary_gap"] = abs(g.salary.to_numpy()[:, None] - values).min(
            axis=1
        )
    x["cap_cost"] = (x.pressure + x.salary - 1).clip(lower=0)
    for name, col in zip(
        ["experienced", "impact_fit", "age_fit", "source_fit", "growth_fit"],
        ["mpg", "impact", "age_input", "origin_playoff", "growth"],
    ):
        x[name] = x[col] * x.playoff
    return x.sort_values(ROUTE).reset_index(drop=True)


def fit(train, test):
    if train.empty:
        return np.full(len(test), 1 / 29)
    a = train[FEATURES].to_numpy(float)
    scale = np.maximum(a.std(axis=0), 1e-6)
    a = a / scale
    y = train.hit.to_numpy()

    def loss(b):
        prob = softmax((a @ b).reshape(-1, 29), axis=1).ravel()
        return -y @ np.log(prob.clip(1e-100)) + 10 * (b @ b), a.T @ (prob - y) + 20 * b

    opt = minimize(loss, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return softmax(
        ((test[FEATURES].to_numpy(float) / scale) @ opt.x).reshape(-1, 29), axis=1
    ).ravel()


def forecast():
    x = choices()
    assert x.groupby(PLAYER).size().eq(29).all()
    for (year, arm), g in x.groupby(TIME):
        past = x[(x.arm == arm) & (x.season < year) & x.moved.eq(1)]
        x.loc[g.index, "destination"] = fit(past, g)
    x["activity"] = (x.history + 5) / (x.groupby(PLAYER).history.transform("sum") + 145)
    x["uniform"] = 1 / 29
    x["joint"] = x.move_rate * x.destination
    out = x[
        ROUTE
        + " seller abbr trained_through day hit moved move_rate uniform activity destination joint".split()
    ].copy()
    out.to_parquet(RESULTS / "route_predictions.parquet", index=False)
    return out
