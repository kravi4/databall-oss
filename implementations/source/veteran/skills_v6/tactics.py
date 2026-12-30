"""Lagged ridge adjusted rates and origin-specific possession models."""

import duckdb
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from veteran.statrapm.fit import design
from .base import L, OUT, ROOT, Y, ARMS, save, require

K = ["points", "rim", "three", "giveaway", "line", "quick", "repeatshot", "setup"]


def extract(db, y):
    a = ROOT / f"var/shotvalue/actions_{y}.parquet"
    return db.execute(f"""with actions as (
 select game_id,source_row,max(if(shot and rim,1,0)) rim,max(if(shot and three,1,0)) three,
 max(if(turnover,1,0)) giveaway,max(if(ft,1,0)) line,
 if(countif(shot)>1,1,0) repeatshot,max(if(shot and assisted,1,0)) setup
 from '{a}' where source_row is not null group by all)
 select c.*,s.inbound,if(c.start_sec-c.end_sec between 0 and 7,1,0) quick,
 coalesce(a.rim,0) rim,coalesce(a.three,0) three,coalesce(giveaway,0) giveaway,coalesce(line,0) line,
 coalesce(repeatshot,0) repeatshot,coalesce(setup,0) setup
 from 'var/court/chains.parquet' c join 'var/shotvalue/states.parquet' s using(game_id,source_row)
 left join actions a using(game_id,source_row) where c.season={y} order by c.game_id,c.source_row""").df()


def solve(g, ids, lam):
    ix = ids.get_indexer(g[L].to_numpy().ravel()).reshape(-1, 10)
    require(ix.min() >= 0, "profile index")
    X = design(ix, len(ids), g.home.to_numpy(float) - 0.5)
    gram = (X.T @ X).toarray()
    reg = np.full(len(gram), float(lam))
    reg[-2:] = [0.001, 5]
    C = cho_factor(gram + np.diag(reg))
    y = g[K].to_numpy(float)
    b = cho_solve(C, X.T @ y)
    cnt = gram.diagonal()[:-2]
    inv = cho_solve(C, np.eye(len(gram))).diagonal()[:-2]
    return b, cnt, inv


def run():
    db = duckdb.connect()
    db.execute("set threads=3; set timezone='UTC'")
    bank = []
    profiles = []
    errors = []
    cov = []
    contexts = []
    for y in Y:
        c = extract(db, y)
        require(not c.duplicated(["game_id", "source_row"]).any(), "duplicate chain")
        save(c, f"pos_{y}")
        for arm in ARMS:
            f = c if arm == "full" else c[c.trusted]
            cov.append(
                [
                    arm,
                    y,
                    f.game_id.nunique(),
                    len(f),
                    f.points.sum(),
                    f.giveaway.sum(),
                    f.three.sum(),
                ]
            )
            if not bank:
                continue
            cutoff = pd.Timestamp(f"{y - 1}-06-01", tz="UTC")
            g = pd.concat(bank[-2:], ignore_index=True)
            g = g[(g.available_at < cutoff) & (g.trusted if arm == "strict" else True)]
            require(g.available_at.max() < cutoff < f.available_at.min(), "future")
            ids = pd.Index(np.unique(g[L].to_numpy()))
            b, n, inv = solve(g, ids, 2500)
            live = g.inbound.isin([1, 2])
            fast, _, _ = solve(g[live], ids, 3200)
            slow, _, _ = solve(g[~live], ids, 3200)
            m = len(ids)
            r = pd.DataFrame(
                {
                    "season": y,
                    "arm": arm,
                    "player_id": ids,
                    "through": g.available_at.max(),
                    "exposure": n[:m] + n[m:],
                    "reliability": 1 - 1250 * (inv[:m] + inv[m:]),
                    "se100": 100 * g.points.std() * np.sqrt(inv[:m] + inv[m:]),
                }
            )
            for off, side in [(0, "o"), (m, "d")]:
                for j, k in enumerate(K):
                    r[side + k] = 100 * b[off : off + m, j]
                r[side + "origin"] = 100 * (fast - slow)[off : off + m, 0]
            profiles.append(r)
            team = (
                g.assign(live=live.astype(float)).groupby("team")[["live", *K]].mean()
            )
            team["team_id"] = team.index
            contexts.append(
                team.reset_index(drop=True).assign(
                    season=y, arm=arm, through=g.available_at.max()
                )
            )
            ix = ids.get_indexer(f[L].to_numpy().ravel()).reshape(-1, 10)

            def forecast(coef):
                def side(j, k):
                    return np.vstack([coef[j : j + m], np.zeros((1, len(K)))])[
                        ix[:, k : k + 5]
                    ].sum(1)

                return (
                    coef[-2]
                    + (f.home.to_numpy(float)[:, None] - 0.5) * coef[-1]
                    + side(0, 0)
                    - side(m, 5)
                )

            P = forecast(b)
            T = np.where(
                f.inbound.isin([1, 2]).to_numpy()[:, None],
                forecast(fast),
                forecast(slow),
            )
            for method, pred in [
                ("league", np.broadcast_to(b[-2], P.shape)),
                ("ridge", P),
                ("origin", T),
            ]:
                pred = pred.copy()
                pred[:, 1:] = np.clip(pred[:, 1:], 0, 1)
                loss = (f[K].to_numpy(float) - pred) ** 2
                for j, k in enumerate(K):
                    errors.append(
                        [
                            arm,
                            y,
                            method,
                            k,
                            len(f),
                            loss[:, j].mean(),
                            pred[:, j].mean(),
                            f[k].mean(),
                        ]
                    )
            if arm == "full":
                save(
                    f[
                        [
                            "season",
                            "game_id",
                            "source_row",
                            "team",
                            "trusted",
                            "points",
                            "inbound",
                        ]
                    ].assign(
                        league=b[-2, 0],
                        ridge=P[:, 0],
                        origin=T[:, 0],
                        innovation=f.points - T[:, 0],
                    ),
                    f"epv_{y}",
                )
            print(y, arm, len(g), len(f), flush=True)
        bank = (bank + [c])[-2:]
    save(pd.concat(profiles), "skills")
    save(pd.concat(contexts), "contexts")
    for name, rows, cols in [
        ("coverage", cov, "arm season games possessions points turnovers three"),
        ("tactical", errors, "arm season method outcome n mse forecast actual"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            OUT / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    run()
