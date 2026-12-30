"""Historical scenario screens. Observed destination retains a factual label."""

import pandas as pd
import numpy as np
import duckdb
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from .base import B, ROOT, TEAM, ARMS, frame, require
from .features import T, G, H, values, enrich, water
from .trials import arrivals


def simulate():
    r = frame("rotation")
    rng = np.random.default_rng(619)
    rows = []
    minutes = []
    for key, g in r.groupby(TEAM):
        if min((g.before > 0).sum(), (g.after > 0).sum()) < 5:
            continue
        sig = g.se100.fillna(3.3).to_numpy()
        mu = g.t_points.fillna(0).to_numpy()
        # Joint draws reuse shocks across both interventions.
        draws = 256
        b = rng.normal(size=(draws, len(g))) * sig
        shock = rng.lognormal(0, 0.30, (draws, len(g)))
        u = rng.random((draws, len(g)))
        sides = []
        for col in ["before", "after"]:
            w = g[col].to_numpy()
            active = (u < np.minimum(0.98, 0.55 + w / 52)) & (w > 0)
            short = active.sum(1) < 5
            active[short] = w > 0
            x = active * shock * w
            m = x * (240 / x.sum(1))[:, None]
            for i in np.flatnonzero(m.max(1) > 48):
                m[i] = water(x[i])
            require(
                np.allclose(m.sum(1), 240) and (m <= 48.00001).all(), "minute draws"
            )
            sides.append(m)
            for i, player in enumerate(g.player_id):
                minutes.append(
                    [
                        *key,
                        player,
                        col,
                        w[i],
                        m[:, i].mean(),
                        *np.quantile(m[:, i], [0.1, 0.9]),
                        (m[:, i] > 0).mean(),
                    ]
                )
        delta = (sides[1] - sides[0]) / 48
        fixed = (water(g.after) - water(g.before)) / 48
        v = (delta * (mu + b)).sum(1)
        rows.append(
            [
                *key,
                fixed @ mu,
                v.mean(),
                *np.quantile(v, [0.1, 0.5, 0.9]),
                (v > 0).mean(),
                (delta @ mu).std(),
                np.sqrt(np.mean(np.sum((delta * sig) ** 2, axis=1))),
            ]
        )
    pd.DataFrame(
        rows,
        columns=TEAM + "fixed mean p10 p50 p90 positive rotation_sd skill_sd".split(),
    ).to_csv(B / "simulation.csv", index=False)
    pd.DataFrame(
        minutes, columns=TEAM + "player_id side projected mean p10 p90 plays".split()
    ).to_parquet(B / "minutes.parquet", index=False)


def run():
    d = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    d.execute(
        f"""copy (select t.season,t.game_id,t.team_id,r.reconciliation,case when t.home then reconciled_home else reconciled_away end as official_adjusted,t.pts from team_games t join reconciled_scores r using(game_id) where t.competition='regular_season') to '{B}/official.parquet' (format parquet)"""
    )
    teams = d.execute(
        "select distinct season, team_id, abbr from teams where is_nba"
    ).df()
    p = arrivals()
    s, c = values()
    a = p[p.season >= 2016].copy()
    a["observed_team"] = a.team_id
    a["any_play"] = a.actual_min.gt(0).astype(float)
    fields = [
        "prior_min",
        "prior_pts",
        "prior_reb",
        "prior_ast",
        "age_input",
        "play_share",
        "injury_games",
        "start_share",
        "trade",
        "signing",
        "offseason",
    ]
    pred = []
    scores = []
    for arm in ARMS:
        g = enrich(a[a.arm == arm], s, c)
        for y in range(2018, 2027):
            h = a[(a.season == y) & (a.arm == arm)]
            t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
            options = c[(c.arm == arm) & (c.season == y)][["team_id"]].drop_duplicates()
            require(len(options) == 30, "destinations")
            z = enrich(h.drop(columns="team_id").merge(options, how="cross"), s, c)
            z["factual"] = z.observed_team == z.team_id
            z["last_train"] = t.label_at.max()
            for label, cols in [
                ("player", fields),
                (
                    "context",
                    fields
                    + T
                    + G
                    + H
                    + ["zthree", "zrim", "zquick", "zlive", "zsetup"],
                ),
            ]:
                scaler = StandardScaler()
                x = scaler.fit_transform(t[cols].fillna(0)).clip(-4, 4)
                test = scaler.transform(z[cols].fillna(0)).clip(-4, 4)
                model = Ridge(alpha=len(t) * 0.35).fit(
                    x, t[["actual_pra", "actual_min"]]
                )
                z[[label + "_pra", label + "_min"]] = np.maximum(0, model.predict(test))
                z[label + "_plays"] = (
                    LogisticRegression(C=0.05)
                    .fit(x, t.any_play)
                    .predict_proba(test)[:, 1]
                )
                u = z[z.factual]
                scores.append(
                    [
                        arm,
                        y,
                        label,
                        len(u),
                        np.mean((u.actual_pra - u[label + "_pra"]) ** 2),
                        np.mean((u.actual_min - u[label + "_min"]) ** 2),
                        np.mean((u.any_play - u[label + "_plays"]) ** 2),
                    ]
                )
            nn = NearestNeighbors(n_neighbors=5).fit(x)
            distances, ix = nn.kneighbors(test)
            z["analog"] = t.display_name.to_numpy()[ix[:, 0]]
            z["distance"] = distances[:, -1] / np.quantile(
                nn.kneighbors()[0][:, -1], 0.95
            )
            z["portable"] = z.groupby("rid").context_pra.transform("mean")
            z["sensitivity"] = z.groupby("rid").context_pra.transform("std")
            z["lift"] = z.context_pra - z.portable
            z["downside"] = z.groupby("rid").context_pra.transform("quantile", q=0.1)
            z["upside"] = z.groupby("rid").context_pra.transform("quantile", q=0.9)
            z["observed_pra"] = z.actual_pra.where(z.factual)
            pred.append(
                z[
                    [
                        "rid",
                        "arm",
                        "season",
                        "player_id",
                        "display_name",
                        "team_id",
                        "observed_team",
                        "cutoff",
                        "last_train",
                        "factual",
                        "observed_pra",
                        "context_pra",
                        "context_min",
                        "context_plays",
                        "portable",
                        "lift",
                        "sensitivity",
                        "downside",
                        "upside",
                        "distance",
                        "analog",
                        "exposure",
                        "reliability",
                    ]
                ]
            )
    z = pd.concat(pred).merge(
        teams, how="left", on=["season", "team_id"], validate="m:1"
    )
    require(z.factual.sum() == 3350 and z.abbr.notna().all(), "team linkage")
    z.to_parquet(B / "destinations.parquet", index=False)
    pd.DataFrame(
        scores,
        columns="arm season method n pra_mse minutes_mse appearance_brier".split(),
    ).to_csv(B / "destination_tests.csv", index=False)
    simulate()


if __name__ == "__main__":
    run()
