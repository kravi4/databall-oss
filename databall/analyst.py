"""Game-matched directional scoring contrasts with paired game resampling."""

import numpy as np
import pandas as pd

from .lineups import LINEUPS, validate


def compare(frame, source, target, seed=2222):
    validate(frame)
    frame = frame.reset_index(drop=True)
    if source == target:
        raise ValueError("Choose two distinct players")
    offense = frame[LINEUPS[:5]]
    subset = frame.loc[offense.eq(target).any(axis=1)].copy()
    subset["on"] = offense.loc[subset.index].eq(source).any(axis=1)
    subset["player"] = subset.pts.where(subset.scorer == target, 0)
    if subset["on"].nunique() != 2:
        raise ValueError("Both on and off conditions are required")
    games = subset.groupby(["game", "on"]).agg(
        n=("pts", "size"), team=("pts", "sum"), player=("player", "sum")
    ).unstack().dropna()
    if len(games) < 2:
        raise ValueError("Need at least two games with both lineup conditions")
    mass = games["n"].min(axis=1).to_numpy()
    rng = np.random.default_rng(seed)
    result = {"games": len(games), "mass_per_arm": int(mass.sum()),
              "games_excluded": int(frame.game.nunique() - len(games))}
    rates = {}
    for name in ("team", "player"):
        rates[name] = games[name].div(games["n"]) * 100
    rates["rest_of_offense"] = rates["team"] - rates["player"]
    deltas = pd.DataFrame({k: t[True] - t[False] for k, t in rates.items()})
    boot = []
    for _ in range(40):
        weights = rng.multinomial(len(mass), np.full(len(mass), 1 / len(mass)), 50) * mass
        boot.extend((weights @ deltas.values) / weights.sum(axis=1, keepdims=True))
    for j, (name, table) in enumerate(rates.items()):
        off, on = np.average(
            table.reindex(columns=[False, True]), axis=0, weights=mass)
        low, high = np.quantile(np.asarray(boot)[:, j], [.025, .975])
        result[name] = {key: round(float(val), 4) for key, val in
                        zip(("off", "on", "change", "lower", "upper"),
                            (off, on, on - off, low, high))}
    result["interpretation"] = "Matched association only. Lineup selection may explain the difference."
    return result
