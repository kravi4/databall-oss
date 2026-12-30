import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from veteran.skills_v7.states import inverse, design
from .base import V6, V7, L, ARMS, B, save


def prior(ids, prev, rho):
    n = len(ids)
    C = np.eye(2 * n) / 2500
    if prev is None:
        return None, C
    players, b, c, role = prev
    ix = players.get_indexer(ids)
    dst = np.flatnonzero(ix >= 0)
    src = ix[dst]
    r = rho + 0.04 * role[src]
    src = np.r_[src, src + len(players)]
    dst = np.r_[dst, dst + n]
    r = np.tile(r, 2)
    m = np.zeros((2 * n, b.shape[1]))
    m[dst] = b[src] * r[:, None]
    C[np.ix_(dst, dst)] += np.outer(r, r) * (
        c[np.ix_(src, src)] - np.eye(len(src)) / 2500
    )
    return m, C


def logistic(X, y):
    reg = np.full(X.shape[1], 500.0)
    reg[-2:] = [0.001, 1]

    def fun(b):
        q = X @ b
        return np.logaddexp(0, q).sum() - q @ y + 0.5 * b @ (reg * b), X.T @ (
            expit(q) - y
        ) + reg * b

    ans = minimize(
        fun,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 150, "ftol": 1e-10},
    )
    assert ans.success, ans.message
    return ans.x, ans.nit


def run():
    rows = []
    log = []
    profile = pd.read_parquet(V7 / "profiles.parquet")
    for arm in ARMS:
        last = {}
        for year in range(2016, 2027):
            g = pd.read_parquet(V6.parent / f"pos_{year - 1}.parquet")
            g = g[
                (g.available_at < pd.Timestamp(f"{year - 1}-06-01", tz="UTC"))
                & (g.trusted if arm == "strict" else True)
            ]
            ids = pd.Index(np.unique(g[L].to_numpy()))
            n = len(ids)
            X = design(
                ids.get_indexer(g[L].to_numpy().ravel()).reshape(-1, 10),
                n,
                g.home.to_numpy(float) - 0.5,
            )
            gram = (X.T @ X).toarray()
            z = (
                profile[(profile.season == year) & (profile.arm == arm)]
                .set_index("player_id")
                .reindex(ids)
            )
            role = np.tanh((z.load.fillna(15).to_numpy() - 15) / 10)
            f = pd.DataFrame(
                {
                    "player_id": ids,
                    "arm": arm,
                    "season": year,
                    "latest8": g.available_at.max(),
                    "exposure8": np.diag(gram)[:n] + np.diag(gram)[n : 2 * n],
                }
            )
            for rho, ks in [
                (0.65, ["points", "giveaway", "line", "repeatshot"]),
                (0.88, ["rim", "three", "quick", "setup"]),
            ]:
                mu, C = prior(ids, last.get(rho), rho)
                prec = inverse(C)
                gram1 = gram.copy()
                gram1[:-2, :-2] += prec
                gram1[-2, -2] += 0.001
                gram1[-1, -1] += 5
                Y = g[ks].to_numpy(float)
                rhs = X.T @ Y
                if mu is not None:
                    rhs[:-2] += prec @ mu
                cov = inverse(gram1)
                b = cov @ rhs
                err = Y - X @ b
                sig = (err * err).sum(0) / (len(g) - len(b))
                last[rho] = ids, b[:-2], cov[:-2, :-2], role
                var = (
                    np.diag(cov)[:n]
                    + np.diag(cov)[n : 2 * n]
                    + 2 * np.diag(cov[:n, n : 2 * n])
                )
                assert (var > 0).all()
                for j, k in enumerate(ks):
                    f["a_" + k] = 100 * b[:n, j]
                    f["b_" + k] = 100 * b[n : 2 * n, j]
                    f["se_" + k] = 100 * np.sqrt(var * sig[j])
            coef, it = logistic(X, g.three.to_numpy(float))
            f["a_logit"] = coef[:n]
            f["b_logit"] = coef[n : 2 * n]
            rows.append(f)
            log.append([arm, year, len(g), n, it])
            print(log[-1], flush=True)
    save(pd.concat(rows), "states")
    pd.DataFrame(
        log, columns=["arm", "season", "possessions", "players", "iterations"]
    ).to_csv(B / "filter.csv", index=False)


if __name__ == "__main__":
    run()
