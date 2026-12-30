"""Joint sufficient statistics for lineup models. Fit each arm independently."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from .archive import CACHE, OUT

SHOTS = ["efg", "three", "rim", "assisted"]
ENDS = ["turnover", "ft_share"]
LINE = [f"{s}{i}" for s in "od" for i in range(1, 6)]


def design(idx, k, home, actor=None):
    n = len(idx)
    row = np.arange(n)
    side = idx.copy()
    side[:, 5:] += k
    # Defense enters with a minus sign, so positive means suppressing the outcome.
    vals = np.broadcast_to([1.0] * 5 + [-1.0] * 5, side.shape)
    offset = 2 * k
    if actor is not None:
        hits = idx[:, :5] == actor[:, None]
        if not (hits.sum(axis=1) == 1).all():
            raise ValueError("shooter missing or duplicated")
        side[row, hits.argmax(axis=1)] = 2 * k + actor
        offset += k
    cols = np.column_stack(
        [side, np.full(n, offset), offset + 1 + np.zeros(n, dtype=int)]
    )
    weights = np.column_stack([vals, np.ones(n), home])
    return csr_matrix(
        (weights.ravel(), cols.ravel(), np.arange(0, n * 12 + 1, 12)),
        shape=(n, offset + 2),
    )


def normal(x, y, w=None):
    tx = x.T if w is None else x.multiply(w[:, None]).T
    return (tx @ x).toarray(), tx @ (100 * y)


def estimate(g, r, k, blocks, penalty=1500.0):
    # Compress to exposed players and unpenalized intercept and home effect.
    active = np.flatnonzero(g.diagonal() > 0)
    ans = np.zeros_like(r)
    if len(active):
        m = g[np.ix_(active, active)]
        m[np.diag_indices(len(m))] += np.where(active < blocks * k, penalty, 1e-8)
        ans[active] = solve(m, r[active], assume_a="pos", check_finite=False)
    return ans


def compute(e, arm, year, dates):
    if arm == "strict":
        e = e[e.trusted]
    e = e.sort_values("available_at")
    ids = e[LINE].fillna(-1).to_numpy(dtype=np.int64)
    valid = (ids.min(axis=1) > 0) & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(
        axis=1
    )
    e = e[valid]
    ids, idx = np.unique(ids[valid].ravel(), return_inverse=True)
    idx = idx.reshape(-1, 10)
    k = len(ids)
    shooter = np.searchsorted(ids, e.actor.fillna(-1).to_numpy(dtype=np.int64))
    shot = e.shot.fillna(False).to_numpy(bool)
    valid_shot = shot & (idx[:, :5] == shooter[:, None]).any(axis=1)
    to, ft, home = (
        e[c].fillna(False).to_numpy(bool) for c in ["turnover", "ft", "home"]
    )
    weight = shot.astype(float) + to + 0.44 * ft
    shots = (
        e[["made_points", "three", "rim", "assisted"]].fillna(0).to_numpy(dtype=float)
    )
    shots[:, 0] /= 2
    times = e.available_at
    start = 0
    results = []
    cumulative = {}
    for cutoff in dates:
        stop = times.searchsorted(cutoff)
        if stop == 0:
            continue
        if stop > start:
            part = slice(start, stop)
            rows = np.arange(start, stop)[valid_shot[part]]
            for key in ["team", "peer", "end"]:
                if key == "end":
                    x = design(idx[part], k, home[part])
                    g, r = normal(
                        x, np.column_stack([to[part], ft[part]]), weight[part]
                    )
                else:
                    x = design(
                        idx[rows],
                        k,
                        home[rows],
                        shooter[rows] if key == "peer" else None,
                    )
                    g, r = normal(x, shots[rows])
                if key in cumulative:
                    cumulative[key][0][:] += g
                    cumulative[key][1][:] += r
                else:
                    cumulative[key] = (g, r)
            start = stop
        data = {
            "player_id": ids,
            "arm": arm,
            "season": year,
            "snapshot": cutoff,
            "latest": times.iloc[stop - 1],
        }
        for key, (g, r) in cumulative.items():
            blocks = (
                ["amp", "opp_adj", "direct"] if key == "peer" else ["off", "suppress"]
            )
            coef = estimate(g, r, k, len(blocks))
            if key == "team":
                data["off_fga"] = g.diagonal()[:k]
                data["def_fga"] = g.diagonal()[k : 2 * k]
            if key == "peer":
                data["own_fga"] = g.diagonal()[2 * k : 3 * k]
            for b, label in enumerate(blocks):
                for j, name in enumerate(ENDS if key == "end" else SHOTS):
                    data[label + "_" + name] = coef[b * k : (b + 1) * k, j]
        result = pd.DataFrame(data)
        results.append(result[result.off_fga + result.def_fga > 0])
    return results


@threadpool_limits.wrap(limits=1)
def build():
    decisions = pd.read_csv(OUT.parent.parent / "results" / "expanded_features.csv")
    audit = []
    frames = []
    previous = None
    for year in range(2015, 2027):
        current = pd.read_parquet(CACHE / f"events_{year}.parquet")
        ids = current[LINE].fillna(-1).to_numpy(np.int64)
        valid = (ids.min(axis=1) > 0) & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(
            axis=1
        )
        shooter = (ids[:, :5] == current.actor.fillna(-1).to_numpy()[:, None]).any(
            axis=1
        )
        audit.append(
            [
                year,
                current.game_id.nunique(),
                len(current),
                valid.sum(),
                current.shot.sum(),
                (valid & shooter & current.shot).sum(),
            ]
        )
        dates = sorted(
            pd.to_datetime(
                decisions[decisions.season == year].move_date.str[:7] + "-01", utc=True
            ).unique()
        )
        dates.append(pd.Timestamp(f"{year}-08-01", tz="UTC"))
        sample = pd.concat([previous, current], ignore_index=True)
        for arm in ["full", "strict"]:
            frames.extend(compute(sample, arm, year, dates))
        previous = current
        print(year, len(frames), flush=True)
    pd.DataFrame(
        audit, columns="season games events valid_lineup fga matched_fga".split()
    ).to_csv(OUT / "coverage.csv", index=False)
    stats = pd.concat(frames, ignore_index=True)
    stats.to_parquet(CACHE / "profiles.parquet", index=False)
    stats[stats.snapshot.dt.month == 8].to_csv(
        OUT / "season_profiles.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    build()
