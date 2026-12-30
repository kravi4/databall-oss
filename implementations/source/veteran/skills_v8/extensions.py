"""Post hoc prediction experiments, held apart from locked tests."""

import duckdb
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from veteran.validation.score import Scores
from .base import B, OUT, ARMS, KEY, M, N, PLAN, read, save, ROOT
from .bench import project


def run():
    loc = OUT / "extensions"
    loc.mkdir()
    a = Scores(loc, PLAN)
    d = read("player")
    out = []
    trans = []
    for arm in ARMS:
        u = d[d.arm == arm].copy()
        # Lagged conditional conversion. Aggregate all prior-year attempts by actor.
        db = duckdb.connect()
        hist = db.execute(
            """select season+1 season,actor player_id,max(available_at) latest_shot,
   count(*) attempts,sum(three::int) threes,sum((three and made_points>0)::int) makes
   from read_parquet('var/shotvalue/actions_*.parquet') where shot and actor is not null
   and (trusted or ?) and available_at<make_date(season,6,1)::timestamptz group by all""",
            [arm == "full"],
        ).df()
        db.close()
        u = u.merge(hist, on=["season", "player_id"], how="left", validate="1:1")
        u["share"] = (u.threes + 8) / (u.attempts + 25)
        u["accuracy"] = (u.makes + 35) / (u.threes + 100)
        u["ep3"] = 3 * u.share * u.accuracy
        q = u.merge(u.assign(season=u.season + 1), on=KEY, suffixes=("", "_lag"))
        cols = M[:5]
        lag = [k + "_lag" for k in cols]
        for yr in range(2018, 2027):
            t = q[q.season < yr]
            h = q[q.season == yr]
            x = t[lag].to_numpy()
            y = t[cols].to_numpy()
            fit = Ridge(alpha=50).fit(x, y)
            U, s, V = np.linalg.svd(fit.coef_, full_matrices=False)
            rank = (U[:, :2] * s[:2]) @ V[:2]
            xx = h[lag].to_numpy()
            for model, z in [
                ("prior", xx),
                ("scalar", 0.78 * xx),
                ("dense", fit.predict(xx)),
                ("rank2", (xx - x.mean(0)) @ rank.T + y.mean(0)),
            ]:
                for j, k in enumerate(cols):
                    err = z[:, j] - h[k].to_numpy()
                    trans.append([arm, yr, model, k, len(h), np.sqrt((err**2).mean())])
        f = read("cases/relocation__" + arm).merge(
            u[KEY + ["share", "accuracy", "ep3", "latest_shot"]],
            on=KEY,
            how="left",
            validate="m:1",
        )
        assert (f.latest_shot.isna() | (f.latest_shot < f.cutoff)).all()
        p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
        keys = KEY + ["rid", "team_id"]
        f = f.merge(
            p[
                keys
                + [
                    "age_input",
                    "prior_min",
                    "role_min",
                    "injury_games",
                    "prior_pts",
                    "prior_reb",
                    "prior_ast",
                ]
            ],
            on=keys,
            validate="1:1",
        )
        base = "actions" if arm == "strict" else "prior_prediction"
        f["prior_pra"] = f.prior_pts + f.prior_reb + f.prior_ast
        f["persistence"] = f.prior_pra.fillna(f[base])
        f["annual_mean"] = f[base]
        f["age_curve"] = (f.age_input - 28).clip(lower=0) ** 2
        f["elasticity"] = (f.role_min - f.prior_min) * f.k_load / 36
        f["drift"] = f.quality * f.age_curve
        f["health8"] = f.injury_games * f.k_hurt
        f["adaptation"] = f.elasticity * f.stability8
        f["hierarchy"] = f[base]
        zcols = (
            M + N + ["elasticity", "age_curve", "drift", "health8", "adaptation", "ep3"]
        )
        for yr in range(2019, 2027):
            mask = f.season == yr
            t = f[(f.season < yr) & (f.label_at < f[mask].cutoff.min())]
            h = f[mask]
            f.loc[mask, "annual_mean"] = t.actual.mean()
            s = StandardScaler()
            x = s.fit_transform(t[zcols].fillna(0)).clip(-4, 4)
            z = s.transform(h[zcols].fillna(0)).clip(-4, 4)
            y = t.actual - t[base]
            fit = Ridge(alpha=len(t), fit_intercept=False).fit(x, y)
            resid = y.to_numpy() - fit.predict(x)
            # Ridge random intercept and slope on destination distance among repeated movers.
            pred = fit.predict(z)
            for i, pid in enumerate(h.player_id):
                idx = t.player_id.eq(pid).to_numpy()
                if idx.any():
                    w = np.c_[np.ones(idx.sum()), x[idx, len(M)]]
                    pred[i] += np.array([1, z[i, len(M)]]) @ np.linalg.solve(
                        w.T @ w + 25 * np.eye(2), w.T @ resid[idx]
                    )
            f.loc[mask, "hierarchy"] = np.maximum(0, h[base] + pred)
        methods = {
            "shot_share": ["share"],
            "conversion": ["accuracy"],
            "expected_three": ["ep3"],
            "two_stage": ["share", "accuracy", "ep3"],
            "adapt": ["adaptation", "elasticity"],
            "aging": ["age_curve", "drift", "health8"],
            "all_extra": zcols,
        }
        for k, v in methods.items():
            f[k] = project(f, v, base, None, "rmse", "relocation")[0]
        a.panel(
            f,
            "relocation",
            arm,
            base,
            ["persistence", "annual_mean", "hierarchy", *methods],
            ["case_id"],
        )
        out.append(f)
    a.finish().to_csv(B / "extensions.csv", index=False)
    pd.DataFrame(trans, columns="arm season model metric n rmse".split()).to_csv(
        B / "transitions.csv", index=False
    )
    save(pd.concat(out), "extensions_cases")


if __name__ == "__main__":
    run()
