"""Chronological acquisition-window hurdles with paired active residuals."""

import numpy as np
import pandas as pd
import duckdb
import pickle
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata, norm
from veteran.validation.score import Scores
from .base import OUT, B, read, save, Q, PLAN, ARMS, ROOT


def windows(g, o):
    db = duckdb.connect()
    db.execute("set timezone='UTC'; set threads=2")
    return db.execute("""with games as (select distinct game_id,season,team_id,game_date,available_at from o),
 h as (select g.rid,g.player_id,g.team_id,j.game_id,j.available_at,
 row_number() over(partition by rid order by j.game_date,j.game_id) seq
 from g join games j using(season,team_id) where j.game_date>g.move_date and j.available_at>g.cutoff qualify seq<=41)
 select h.rid,seq,h.available_at,coalesce(o.minutes,0) m,coalesce(o.pra,0) y,coalesce(o.fga,0) u,
 coalesce(o.pts,0) pts,coalesce(o.reb,0) reb,coalesce(o.ast,0) ast,coalesce(o.tov,0) tov
 from h left join o using(player_id,team_id,game_id) order by 1,2""").df()


def run():
    loc = OUT / "joint"
    loc.mkdir()
    a = Scores(loc, PLAN)
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    obs = read("observed")
    saveobs = []
    blocks = []
    stats = []
    rng = np.random.default_rng(9401)
    for arm in ARMS:
        g = read("cases/relocation__" + arm)
        k = ["arm", "player_id", "team_id", "season", "rid"]
        g = g.merge(
            p[
                k
                + [
                    "prior_min",
                    "age_input",
                    "role_min",
                    "play_share",
                    "prior_price",
                    "injury_games",
                    "kind",
                    "offseason",
                    "coach_unknown",
                ]
            ],
            on=k,
            validate="1:1",
        )
        g["inc"] = g["actions" if arm == "strict" else "prior_prediction"]
        g["shift"] = g.role_min - g.prior_min
        g["press"] = g["shift"] * g.elasticity
        g["trade9"] = g.kind.eq("trade") * 1.0
        cols = [
            "inc",
            "role_min",
            "play_share",
            "age_input",
            "prior_price",
            "injury_games",
            "shift",
            "press",
            "trade9",
            "offseason",
            "coach_unknown",
            "quality",
            "stability8",
        ] + Q
        raw = windows(g, obs)
        saveobs.append(raw.assign(arm=arm))
        for horizon in [5, 10, 15, 25, 41]:
            r = raw[raw.seq <= horizon].groupby("rid")
            z = r[["y", "m", "u", "pts", "ast", "reb", "tov"]].mean()
            z["closed"] = r.available_at.max()
            z["n"] = r.size()
            f = g.merge(z[z.n == horizon].reset_index(), on="rid", validate="1:1")
            if horizon == 25:
                assert len(f) == len(g)
                np.testing.assert_allclose(f.actual, f.y, atol=1e-5)
            f["actual"] = f.y
            f["actual_rate"] = f.y / f.m.clip(lower=0.5)
            f["actual_usage"] = f.u / f.m.clip(lower=0.5)
            f["d"] = (f.m > 0) * 1.0
            for k in [
                "shared",
                "independent",
                "paired",
                "copula",
                "adaptive",
                "count",
                "integrated",
                "direct",
            ]:
                f[k] = f.inc
            f["minutes9"] = f.role_min
            f["baseline_minutes"] = f.role_min
            f["prob9"] = np.nan
            for year in range(2019, 2027):
                h = f[f.season == year]
                t = f[(f.season < year) & (f.closed < h.cutoff.min())]
                if h.empty or len(t) < 30:
                    continue
                sc = StandardScaler()
                x = sc.fit_transform(t[cols].fillna(0)).clip(-4, 4)
                z = sc.transform(h[cols].fillna(0)).clip(-4, 4)
                active = t.d.eq(1).to_numpy()
                clf = (
                    LogisticRegression(C=0.1, max_iter=400).fit(x, t.d)
                    if t.d.nunique() > 1
                    else None
                )
                prob = (
                    clf.predict_proba(z)[:, 1] if clf else np.full(len(h), t.d.mean())
                )
                Y = t.loc[active, ["m", "actual_rate", "actual_usage"]].to_numpy()
                model = Ridge(alpha=0.1 * len(t)).fit(x[active], Y)
                mu = model.predict(z)
                res = Y - model.predict(x[active])
                direct = Ridge(alpha=len(t)).fit(x, t.y - t.inc)
                f.loc[h.index, "direct"] = np.maximum(0, h.inc + direct.predict(z))
                f.loc[h.index, "prob9"] = prob
                f.loc[h.index, "shared"] = np.maximum(
                    0, prob * mu[:, 0].clip(0, 48) * mu[:, 1].clip(0)
                )
                f.loc[h.index, "minutes9"] = prob * mu[:, 0].clip(0, 48)
                f.loc[h.index, "closed_train"] = str(t.closed.max())
                # Cross-equation empirical Bayes shift using repeated players only.
                group = (
                    pd.DataFrame(res)
                    .assign(pid=t.loc[active, "player_id"].values)
                    .groupby("pid")
                )
                offsets = (
                    group.sum()
                    .div(group.size() + 8, axis=0)
                    .reindex(h.player_id)
                    .fillna(0)
                    .to_numpy()
                )
                # Exposure offset quasi-likelihood, with estimated overdispersion.
                from scipy.optimize import minimize

                xx = np.c_[np.ones(len(Y)), x[active]]
                yy = t.loc[active, "y"].to_numpy() * horizon
                exposure = Y[:, 0] * horizon

                def obj(b):
                    linear = xx @ b
                    mean = exposure * np.exp(linear)
                    return (mean - yy * linear).mean() + 0.5 * b @ b, xx.T @ (
                        mean - yy
                    ) / len(yy) + b

                sol = minimize(obj, np.zeros(xx.shape[1]), jac=True, method="L-BFGS-B")
                assert sol.success
                f.loc[h.index, "count"] = f.loc[h.index, "minutes9"] * np.exp(
                    np.c_[np.ones(len(h)), z] @ sol.x
                )
                ranks = (rankdata(res, axis=0) - 0.5) / len(res)
                cov = np.corrcoef(norm.ppf(ranks).T)
                u = norm.cdf(rng.multivariate_normal(np.zeros(3), cov, 2048))
                mapped = np.column_stack(
                    [np.quantile(res[:, j], u[:, j]) for j in range(3)]
                )
                with open(B / f"joint_{arm}_{horizon}_{year}.pkl", "wb") as file:
                    pickle.dump((cols, sc, clf, model, direct, sol.x, res, cov), file)
                for j, i in enumerate(h.index):
                    m = (mu[j, 0] + res[:, 0]).clip(0, 48)
                    rate = (mu[j, 1] + res[:, 1]).clip(0)
                    f.loc[i, "independent"] = prob[j] * m.mean() * rate.mean()
                    f.loc[i, "paired"] = prob[j] * np.mean(m * rate)
                    f.loc[i, "cov9"] = prob[j] * np.mean(
                        (m - m.mean()) * (rate - rate.mean())
                    )
                    adj = mu[j] + offsets[j]
                    f.loc[i, "adaptive"] = prob[j] * np.mean(
                        (adj[0] + res[:, 0]).clip(0, 48) * (adj[1] + res[:, 1]).clip(0)
                    )
                    f.loc[i, "copula"] = prob[j] * np.mean(
                        (mu[j, 0] + mapped[:, 0]).clip(0, 48)
                        * (mu[j, 1] + mapped[:, 1]).clip(0)
                    )
                    f.loc[i, "integrated"] = max(
                        0, f.loc[i, "v9_joint"] + f.loc[i, "cov9"]
                    )
            a.panel(
                f,
                "pra" + str(horizon),
                arm,
                "inc",
                [
                    "shared",
                    "independent",
                    "paired",
                    "copula",
                    "adaptive",
                    "count",
                    "integrated",
                    "direct",
                    "v9_opportunity",
                    "v9_joint",
                ],
                ["case_id"],
                save=False,
            )
            q = f.copy()
            q.actual = q.m
            assert q.role_min.notna().all()
            a.panel(
                q,
                "min" + str(horizon),
                arm,
                "baseline_minutes",
                ["minutes9"],
                ["case_id"],
                save=False,
            )
            for group, v in f[f.prob9.notna()].groupby("kind"):
                stats.append(
                    [
                        arm,
                        horizon,
                        group,
                        len(v),
                        v.cov9.mean(),
                        v.cov9.std(),
                        np.mean((v.prob9 - v.d) ** 2),
                        np.mean(abs(v.paired - v.actual)),
                        np.mean(abs(v.independent - v.actual)),
                    ]
                )
            blocks.append(f.assign(window=horizon))
            print(arm, horizon, len(f))
    save(pd.concat(blocks), "joint_cases")
    save(pd.concat(saveobs), "windows")
    pd.DataFrame(
        stats,
        columns="arm horizon mechanism n shift sd brier paired_mae independent_mae".split(),
    ).to_csv(B / "dependence.csv", index=False)
    a.finish().to_csv(B / "joint_scores.csv", index=False)


if __name__ == "__main__":
    run()
