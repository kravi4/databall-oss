"""Annual Gaussian filtering with full player covariance, eight response columns."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from veteran.statrapm.fit import design
from veteran.skills_v6.tactics import K
from .base import OUT, ROOT, L, Y, ARMS, require, save

RHO = 0.78


def inverse(a):
    return cho_solve(cho_factor(a), np.eye(len(a)))


def transition(prev, ids):
    n = len(ids)
    prior = np.eye(2 * n) / 2500
    mu = np.zeros((2 * n, len(K)))
    if prev is not None:
        players, b, c = prev
        old = players.get_indexer(ids)
        new = np.flatnonzero(old >= 0)
        src = np.r_[old[new], old[new] + len(players)]
        dst = np.r_[new, new + n]
        mu[dst] = RHO * b[src]
        prior[np.ix_(dst, dst)] += RHO**2 * (
            c[np.ix_(src, src)] - np.eye(len(src)) / 2500
        )
    return mu, prior


def update(g, prev):
    ids = pd.Index(np.unique(g[L].to_numpy()))
    n = len(ids)
    mu, P = transition(prev, ids)
    X = design(
        ids.get_indexer(g[L].to_numpy().ravel()).reshape(-1, 10),
        n,
        g.home.to_numpy(float) - 0.5,
    )
    y = g[K].to_numpy(float)
    gram = (X.T @ X).toarray()
    rhs = X.T @ y
    prec = inverse(P)
    rhs[:-2] += prec @ mu
    gram[:-2, :-2] += prec
    gram[-2, -2] += 0.001
    gram[-1, -1] += 5
    cov = inverse(gram)
    b = cov @ rhs
    err = y - X @ b
    S = err.T @ err / (len(g) - len(b))
    marginal = cov.diagonal()[:-2]
    netvar = marginal[:n] + marginal[n:] + 2 * np.diag(cov[:n, n : 2 * n])
    require((netvar > 0).all(), "variance")
    a = pd.DataFrame(
        {
            "player_id": ids,
            "se": 100 * np.sqrt(netvar * S[0, 0]),
            "precision_gain": 1 - netvar * 1250,
            "exposure": np.bincount(
                ids.get_indexer(g[L].to_numpy().ravel()), minlength=n
            ),
        }
    )
    for j, k in enumerate(K):
        a["o" + k] = 100 * b[:n, j]
        a["d" + k] = 100 * b[n : 2 * n, j]
    a["innovation"] = a.opoints + a.dpoints - 100 * (mu[:n, 0] + mu[n:, 0])
    return a, (ids, b[:-2], cov[:-2, :-2]), S


def role(obs):
    o = obs.sort_values(["player_id", "available_at"]).copy()
    o["active"] = (o.minutes > 0) * 1.0
    o["hurt"] = o.injury.fillna(False).astype(float)
    o["short"] = o.groupby("player_id").cumcount(ascending=False) < 10
    p = o.groupby("player_id").agg(
        games=("minutes", "size"),
        played=("active", "sum"),
        minsum=("minutes", "sum"),
        production=("pra", "sum"),
        attempts=("fga", "sum"),
        injuries=("hurt", "sum"),
        vol=("minutes", "std"),
    )
    p["pplay"] = (p.played + 4) / (p.games + 6)
    p["minutes_if"] = (p.minsum + 80) / (p.played + 4)
    p["load"] = p.pplay * p.minutes_if
    p["rate"] = (p.production + 80) / (p.minsum + 140) * 36
    p["volume"] = (p.attempts + 45) / (p.minsum + 140) * 36
    p["trend"] = o[o.short].groupby("player_id").minutes.mean() - p.load
    p["absence"] = (p.injuries + 1) / (p.games + 20)
    p["vol"] = p.vol.fillna(0)
    return p.reset_index()


def run():
    obs = pd.read_parquet(ROOT / "var/skills_v5/observed.parquet")
    result = []
    audit = []
    for arm in ARMS:
        prev = None
        for y in list(Y)[1:]:
            date = pd.Timestamp(f"{y - 1}-06-01", tz="UTC")
            x = pd.read_parquet(ROOT / f"var/skills_v6/pos_{y - 1}.parquet")
            g = x[(x.available_at < date) & (x.trusted if arm == "strict" else True)]
            z = obs[
                (obs.season == y - 1)
                & (obs.available_at < date)
                & (obs.trusted if arm == "strict" else True)
            ]
            a, prev, sigma = update(g, prev)
            a = a.merge(role(z), on="player_id", how="outer", validate="1:1")
            a["state_clock"] = max(z.available_at.max(), g.available_at.max())
            result.append(a.assign(arm=arm, season=y))
            np.savez_compressed(
                OUT / f"filter_{arm}_{y}.npz",
                player=prev[0].to_numpy(),
                mean=prev[1],
                row_cov=prev[2],
                outcome_cov=sigma,
            )
            audit.append(
                [y, arm, len(g), len(z), len(a), a.state_clock.max(), date, a.se.mean()]
            )
            print(audit[-1], flush=True)
    save(pd.concat(result), "profiles")
    pd.DataFrame(
        audit,
        columns="season arm possessions player_rows profiles through freeze mean_se".split(),
    ).to_csv(OUT / "filter.csv", index=False)


if __name__ == "__main__":
    run()
