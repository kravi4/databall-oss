"""Out-of-season defensive, role and career forecasts."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from ..expansion.population import CACHE

ROLES = ["creator", "interior", "spacer", "connector"]
FEATURES = [
    "age_input",
    "age_missing",
    "delta_min",
    "delta_rate",
    "prior_min",
    "prior_pts",
    "prior_ast",
    "prior_reb",
    "defense",
    "exposure",
    "steal_rate",
    "block_rate",
    "mpg",
    "volume",
    "older_mpg",
    "older_volume",
    "prior_price",
    "pay_unknown",
    "play_share",
    "recent_load",
    "injury_games",
    "recent_injury",
    "inactive_days",
    "trade",
    "claim",
    "offseason",
    "limited_term",
    "batch_load",
    "three_rate",
    "efficiency",
    "no_prior",
] + ROLES
EXTRA = ["blend_min", "blend_pra", "rapm_proxy", "stock_proxy", "projected_price"]


def inputs():
    x = pd.read_parquet(CACHE / "roster_panel.parquet")
    x["no_prior"] = x.mins.isna().astype(int)
    for col in [
        "mins",
        "steals",
        "blocks",
        "boards",
        "assists",
        "attempts",
        "threes",
        "mpg",
        "older_mpg",
        "volume",
        "older_volume",
        "defense",
        "exposure",
    ]:
        x[col] = x[col].fillna(0.0)
    minutes = x.mins + 70
    x["steal_rate"] = 36 * x.steals / minutes
    x["block_rate"] = 36 * x.blocks / minutes
    x["role"] = np.select(
        [
            x.assists / minutes > 0.14,
            x.boards / minutes > 0.23,
            x.threes / (x.attempts + 20) > 0.38,
        ],
        ROLES[:3],
        default=ROLES[3],
    )
    x.loc[x.no_prior.eq(1), "role"] = "unknown"
    for role in ROLES:
        x[role] = (x.role == role).astype(int)
    x["rapm_proxy"] = x.defense * x.blend_min / 48
    x["stock_proxy"] = (x.steal_rate + x.block_rate) * x.blend_min / 36
    return x


def ridge(train, test, cols, y, penalty=0.2):
    scale = StandardScaler().fit(train[cols])
    fit = Ridge(alpha=len(train) * penalty).fit(scale.transform(train[cols]), y)
    return fit.predict(scale.transform(test[cols]).clip(-5, 5))


def role_floor(train, test):
    # Only use resolved low-cost historical signings. One observation per other player.
    pool = train[
        (train.kind == "signing")
        & ~train.limited_term.astype(bool)
        & train.actual_price.between(0, 0.02)
    ]
    pool = pool.sort_values(["move_date", "rid"]).drop_duplicates(
        "player_id", keep="last"
    )
    targets = pool[["actual_pra", "actual_stop", "actual_stocks"]].to_numpy()
    ids = pool.player_id.to_numpy()
    roles = pool.role.to_numpy()
    rows = []
    for pid, role in zip(test.player_id, test.role):
        other = ids != pid
        matches = other & (roles == role) & (role != "unknown")
        n = matches.sum()
        prior = targets[other].mean(axis=0) if other.any() else np.zeros(3)
        floor = (targets[matches].sum(axis=0) + 8 * prior) / (n + 8)
        rows.append([n, *floor])
    return np.array(rows)


def short(x):
    outputs = []
    for (arm, year), group in x.groupby(["arm", "season"]):
        test = group.copy()
        train = x[
            (x.arm == arm)
            & (x.season < year)
            & (x.label_at < test.cutoff.min())
            & ~x.released
        ]
        test["trained_to"] = train.label_at.max()
        test[["role_n", "role_pra", "role_stop", "role_stocks"]] = role_floor(
            train, test
        )
        if len(train):
            est = ridge(
                train,
                test,
                FEATURES + EXTRA,
                train[["actual_stop", "actual_stocks", "actual_min", "actual_pra"]],
            )
            test[["stop", "stocks", "new_min", "new_pra"]] = est
        else:
            test[["stop", "stocks", "new_min", "new_pra"]] = test[
                ["rapm_proxy", "stock_proxy", "blend_min", "blend_pra"]
            ].to_numpy()
        for col in ["stocks", "new_min", "new_pra"]:
            test[col] = test[col].clip(lower=0)
        test.loc[test.released, ["stop", "stocks", "new_min", "new_pra"]] = 0
        test["role_edge"] = test.new_pra - test.role_pra
        test["defense_edge"] = test.stop - test.role_stop
        outputs.append(test)
    return pd.concat(outputs, ignore_index=True)


def trajectories(x):
    panel = pd.read_parquet(CACHE / "followup.parquet")
    outputs = []
    for horizon in [1, 2, 3]:
        known = panel[panel.y == horizon].drop(columns="y")
        joined = x.merge(known, on="rid", how="left", validate="one_to_one")
        for (arm, year), part in joined.groupby(["arm", "season"]):
            test = part.copy()
            train = joined[
                (joined.arm == arm)
                & (joined.closed < test.cutoff.min())
                & (joined.season + horizon < year)
            ]
            test["horizon"] = horizon
            test["trajectory_until"] = train.closed.max()
            test["samples"] = len(train)
            if len(train):
                values = ridge(
                    train,
                    test,
                    FEATURES + EXTRA + ["released", "stop", "stocks"],
                    train[["realized_min", "realized_pra", "appeared"]],
                )
                test[["future_min", "future_pra", "return_probability"]] = values
            else:
                test[["future_min", "future_pra"]] = test[
                    ["blend_min", "blend_pra"]
                ].to_numpy()
                test["return_probability"] = test.mins.gt(0).astype(float)
            # Recalibrate the incumbent alone to separate the horizon effect from richer features.
            for metric in ["min", "pra"]:
                base = "blend_" + metric
                if len(train):
                    calibrated = (
                        Ridge(alpha=1.0)
                        .fit(train[[base]], train["realized_" + metric])
                        .predict(test[[base]])
                    )
                    test["cal_" + metric] = calibrated.clip(0)
                else:
                    test["cal_" + metric] = test[base]
            test["return_probability"] = test.return_probability.clip(0, 1)
            for col in ["future_min", "future_pra"]:
                test[col] = test[col].clip(lower=0)
            outputs.append(
                test[
                    "rid arm player_id display_name move_date team_id season cutoff horizon samples trajectory_until closed blend_min blend_pra cal_min cal_pra mpg volume future_min future_pra return_probability realized_min realized_pra appeared".split()
                ]
            )
    return pd.concat(outputs, ignore_index=True)


def build():
    x = short(inputs())
    future = trajectories(x)
    x = x.merge(
        future.pivot(index="rid", columns="horizon", values="future_pra").add_prefix(
            "year_"
        ),
        on="rid",
        validate="one_to_one",
    )
    x.to_parquet(CACHE / "roster_forecasts.parquet", index=False)
    future.to_parquet(CACHE / "career.parquet", index=False)
    print(future.groupby(["arm", "horizon"]).realized_min.count())


if __name__ == "__main__":
    build()
