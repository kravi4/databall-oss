"""Pregame pair residuals and expected distributions of five-player units."""

from itertools import combinations
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from .impact import LINEUPS, CACHE, history, read

ROLES = [f"role_{i}" for i in range(10)]
LEFT, RIGHT = np.triu_indices(5, 1)


def pairs(g, p):
    """Estimate residual points per 100 with a pooled archetype prior."""
    k = len(p)
    ids = p.index.get_indexer(g[LINEUPS].to_numpy().ravel()).reshape(-1, 10)
    if ids.min() < 0:
        raise ValueError("Unrated lineup")
    off, defense = ids[:, :5], ids[:, 5:]
    n = g.n.to_numpy(float)
    residual = 100 * g.pts.to_numpy(float) - n * (
        p.off.to_numpy()[off].sum(1) - p.defense.to_numpy()[defense].sum(1)
    )
    home = g.home.to_numpy(int)
    residual -= n * (np.bincount(home, residual) / np.bincount(home, n))[home]
    roles = p[ROLES].to_numpy()

    def matrix(five, sign):
        a, b = five[:, LEFT], five[:, RIGHT]
        key = (np.minimum(a, b) * k + np.maximum(a, b)).ravel()
        unique, idx = np.unique(key, return_inverse=True)
        i, j = divmod(unique, k)
        weight = np.bincount(idx, np.repeat(n, 10))
        score = np.bincount(idx, np.repeat(sign * residual, 10))

        # Pool both orders, then remove additive role means.
        def pool(values):
            m = (roles[i].T * values) @ roles[j]
            return m + m.T

        support = pool(weight)
        z = pool(score) / (support + 10000.0)
        freq = support.sum(0) / support.sum()
        z = z - (z @ freq)[:, None] - freq @ z + freq @ z @ freq
        matrix = roles @ z @ roles.T
        est = (score + 10000 * matrix[i, j]) / (weight + 10000)
        matrix[i, j] = matrix[j, i] = est
        counts = np.zeros_like(matrix)
        counts[i, j] = counts[j, i] = weight
        return matrix, counts

    attack, na = matrix(off, 1)
    prevent, nd = matrix(defense, -1)
    return attack, prevent, na + nd


def allocate(weights):
    """Proportional water filling with a 42-minute average cap."""
    weights = np.array(weights, float)
    if np.any(weights < 0) or np.count_nonzero(weights) < 6:
        raise ValueError("Insufficient positive rotation weights")
    out = np.zeros_like(weights)
    active = weights > 0
    while True:
        out[active] = (
            (240 - out[~active].sum()) * weights[active] / weights[active].sum()
        )
        capped = active & (out > 42)
        if not capped.any():
            return out
        out[capped] = 42
        active[capped] = False


@lru_cache(maxsize=64)
def units(k):
    five = np.array(list(combinations(range(k), 5)))
    x = np.zeros((len(five), k))
    x[np.arange(len(five))[:, None], five] = 1
    return five, x


def distribute(minutes, prior):
    """Entropy projection of continuity preferences onto the target minutes."""
    active = np.flatnonzero(minutes > 0)
    local, x = units(len(active))
    five = active[local]
    target = minutes[active] / 48
    base = prior[five[:, LEFT], five[:, RIGHT]].sum(axis=1)

    def loss(theta):
        score = base + x @ theta
        return logsumexp(score) - target @ theta, softmax(score) @ x - target

    fit = minimize(
        loss,
        np.log(target / (1 - target)),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-14, "maxiter": 300},
    )
    prob = softmax(base + x @ fit.x)
    err = np.max(abs(prob @ x * 48 - minutes[active]))
    if err > 0.001:
        raise ValueError(f"Lineup minutes mismatch {err}")
    share = np.zeros_like(prior)
    share[np.ix_(active, active)] = x.T @ (prob[:, None] * x)
    np.fill_diagonal(share, 0)
    return five, prob, share, err


def simulate(team, row, roster, moves, p, matrices):
    inc = moves.loc[moves.to_team_id == team, "workload"]
    out = moves.index[moves.from_team_id == team]
    roster = roster.drop(inc.index, errors="ignore")
    players = roster.index.union(inc.index)
    ix = p.index.get_indexer(players)
    if min(ix) < 0 or not len(inc):
        raise ValueError("Missing roster evidence")
    atk, df, support = [m[np.ix_(ix, ix)] for m in matrices]
    state = p.loc[players]
    role = state[ROLES].to_numpy()
    off = state.off.to_numpy()
    defense = state.defense.to_numpy()
    incoming = players.isin(inc.index)
    leaving = players.isin(out)
    old = roster.total_min / row.team_n
    recent = roster.recent_min.fillna(0) / min(5, row.team_n)
    demand = (0.7 * old + 0.3 * recent).reindex(players, fill_value=0).to_numpy()
    before = allocate(demand)
    proposed = before.copy()
    proposed[leaving] = 0
    proposed[incoming] = inc.reindex(players[incoming])
    # Allocate the net minutes change preferentially to similar retained roles.
    mismatch = (proposed - before) @ role
    retained = ~(incoming | leaving)
    proposed[retained] *= np.exp(np.clip(-role[retained] @ mismatch / 24, -1, 1))
    after = allocate(proposed)
    delta = (after - before) / 48
    record = dict(
        rotation_off=delta @ off,
        rotation_def=delta @ defense,
        displaced=np.maximum(before - after, 0)[retained].sum(),
        arrival_min=after[incoming].sum(),
    )
    prior = 0.20 * np.log1p(support / 200) - 0.5 * (role @ role.T)
    labels = [
        "arrival" if a else "departure" if d else "retained"
        for a, d in zip(incoming, leaving)
    ]
    minutes = pd.DataFrame(
        dict(player_id=players, status=labels, before=before, after=after)
    )
    tops = []
    for phase, mins, sign in [("before", before, -1), ("after", after, 1)]:
        five, prob, share, err = distribute(mins, prior)
        record[phase + "_error"] = err
        record[phase + "_unseen"] = share[support == 0].sum() / 20
        for label, score in [("syn_off", atk), ("syn_def", df)]:
            record[label] = record.get(label, 0) + sign * (share * score).sum() / 2
        order = np.argsort(-prob)
        ranked = list(order[:5])
        has_arrival = incoming[five].any(axis=1)
        if has_arrival.any() and not has_arrival[ranked].any():
            ranked.append(order[has_arrival[order]][0])
        for i in ranked:
            ids = players[five[i]]
            tops.append(
                dict(
                    phase=phase,
                    expected_minutes=48 * prob[i],
                    has_arrival=has_arrival[i],
                    unseen_pairs=(support[five[i, LEFT], five[i, RIGHT]] == 0).sum(),
                    pair_off=atk[five[i, LEFT], five[i, RIGHT]].sum(),
                    pair_def=df[five[i, LEFT], five[i, RIGHT]].sum(),
                    unit_rapm=(off[five[i]] + defense[five[i]]).sum(),
                    **dict(zip(LINEUPS[:5], ids)),
                )
            )
    # Fixed workload comparison uses unadjusted role minutes and pair products.
    fixed = before.copy()
    fixed[leaving] = 0
    fixed[incoming] = inc.reindex(players[incoming])

    def independent(m):
        weight = np.outer(m, m)
        np.fill_diagonal(weight, 0)
        return weight / weight.sum() * 10

    change = independent(fixed) - independent(before)
    record.update(fixed_off=(change * atk).sum(), fixed_def=(change * df).sum())
    return record, minutes, pd.DataFrame(tops)


@threadpool_limits.wrap(limits=1)
def run(sample, workload=None):
    games, rosters, movers = map(read, ["matchups", "incumbents", "player_features"])
    profiles = pd.read_parquet(CACHE.parent / "profiles.parquet")
    features = []
    projections = []
    units_out = []
    for (year, stamp, arm), group in sample.groupby(["season", "move_date", "arm"]):
        date = stamp.date()
        cutoff = group.cutoff.iloc[0]

        def at(df):
            return df[(df.arm == arm) & (df.move_date == date)]

        g = history(games, year, date, cutoff, arm)
        p = at(profiles).set_index("player_id")
        moves = at(movers).set_index("player_id")
        if workload is not None:
            estimates = workload[
                (workload.arm == arm) & (workload.move_date == stamp)
            ].set_index("player_id")
            moves = moves.copy()
            moves.loc[estimates.index, "workload"] = estimates.expected_min
        r = at(rosters)
        if (
            (r.last_seen >= cutoff).any()
            or (p.cutoff != cutoff).any()
            or g.n.sum() != group.possessions.iloc[0]
        ):
            raise ValueError("Snapshot mismatch")
        matrices = pairs(g, p)
        for row in group.itertuples():
            roster = r[r.team_id == row.team_id].set_index("player_id")
            stats, mins, tops = simulate(row.team_id, row, roster, moves, p, matrices)
            meta = dict(move_date=stamp, arm=arm, team_id=row.team_id, season=year)
            features.append(dict(**meta, **stats))
            projections.append(mins.assign(**meta))
            units_out.append(tops.assign(**meta))
        if (
            stamp == sample.loc[sample.season == year, "move_date"].max()
            and arm == "strict"
        ):
            print("Completed", year, flush=True)
    return (
        pd.DataFrame(features),
        pd.concat(projections, ignore_index=True),
        pd.concat(units_out, ignore_index=True),
    )
