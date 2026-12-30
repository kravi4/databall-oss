"""Finite stress frontier for executed packages. No behavior policy assumed."""

import numpy as np
import pandas as pd
import itertools
from .base import read, save, csv


def frontier(g, shocks, cap):
    X = np.array(list(itertools.product([0, 1], repeat=len(g))))
    valid = (X.sum(1) <= 2) & (X @ g.cost.values <= cap)
    for _, u in g.reset_index(drop=True).groupby("trade_id"):
        valid &= X[:, u.index].max(1) == X[:, u.index].min(1)
    for _, u in g.reset_index(drop=True).groupby("player_id"):
        valid &= X[:, u.index].sum(1) <= 1
    X = X[valid]
    m = X @ g.forecast.values
    draws = shocks @ X.T + m
    var = draws.var(0)
    low = np.partition(draws, 51, axis=0)[:51].mean(0)
    ce = -10 * np.log(np.exp(-draws / 10).mean(0))
    for name, objective in [
        ("mean", m),
        ("variance", m - 0.025 * var),
        ("tail", 0.75 * m + 0.25 * low),
        ("exponential", ce),
        ("robust", m - 0.5 * np.sqrt(var)),
    ]:
        i = objective.argmax()
        yield [
            name,
            len(X),
            int(X[i].sum()),
            m[i],
            X[i] @ g.actual.values,
            var[i],
            low[i],
            objective[i],
            X[i] @ g.cost.values,
        ]


def run():
    z = read("economic").merge(
        read("insertion")[["panel", "rid", "forecast", "spread"]],
        on=["panel", "rid"],
        validate="1:1",
    )
    rng = np.random.default_rng(10407)
    rows = []
    for key, g in z.groupby(["panel", "season", "team_id", "move_date"]):
        a = rng.standard_normal((512, len(g)))
        b = rng.standard_normal((512, 1))
        for rho in [0, 0.4, 0.8]:
            shocks = (np.sqrt(rho) * b + np.sqrt(1 - rho) * a) * g.spread.values
            shocks -= shocks.mean(0)
            for cap in [0.1, 0.2, 0.35]:
                for score in frontier(g, shocks, cap):
                    rows.append([*key, rho, cap, len(g), *score])
    h = pd.DataFrame(
        rows,
        columns="arm season team_id day rho limit10 candidates policy feasible selected expected realized variance tail objective cost".split(),
    )
    assert (h.cost <= h.limit10 + 1e-9).all()
    save(h, "frontier")
    a = (
        h.groupby(["arm", "rho", "limit10", "policy"])
        .agg(
            n=("day", "size"),
            choice=("feasible", lambda v: (v > 1).sum()),
            active=("selected", lambda v: (v > 0).sum()),
            players=("selected", "sum"),
            expected=("expected", "sum"),
            realized=("realized", "sum"),
            tail=("tail", "sum"),
        )
        .reset_index()
    )
    csv(a, "policies")
    print(a.query("arm=='strict' and rho==.4 and limit10==.2"))


if __name__ == "__main__":
    run()
