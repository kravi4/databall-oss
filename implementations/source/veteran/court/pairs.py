"""Point-in-time, outcome-specific pair residuals and projected co-minutes."""

import numpy as np
import pandas as pd
import duckdb
from threadpoolctl import threadpool_limits
from ..statrapm.fit import LINE, design, estimate, normal
from . import SRC, OUT, CACHE

KEY = ["move_date", "team_id", "arm"]
TAGS = ["pts", "turn", "ft", "three", "three_pts", "two_pts"]
L, R = np.triu_indices(5, 1)
ROLES = ["creator", "inside", "perimeter", "other", "unknown"]


def overlap(mins):
    # Systematic sampling with five evenly spaced points. Integrate over
    # every change of the starting point. Randomize order to avoid fixed pairs.
    p = np.asarray(mins, dtype=float) / 48
    assert (p >= 0).all() and p.max() <= 1 and p.sum() < 5.00001
    if abs(p.sum() - 5) < 1e-5:
        p *= 5 / p.sum()
    absent = 5 - p.sum()
    weights = np.r_[p, np.repeat(max(0, absent) / 5, 5)]
    n = len(weights)
    rng = np.random.default_rng(527)
    result = np.zeros((n, n))
    for _ in range(16):
        perm = rng.permutation(n)
        ends = np.cumsum(weights[perm])
        ends[-1] = 5.0
        edges = np.sort(np.r_[0.0, ends % 1, 1.0])
        widths = np.diff(edges)
        start = (edges[1:] + edges[:-1]) / 2
        drawn = perm[np.searchsorted(ends, start[:, None] + np.arange(5), side="left")]
        x = np.zeros((len(widths), n))
        x[np.arange(len(widths))[:, None], drawn] = 1
        result += (x.T * widths) @ x / 16
    np.testing.assert_allclose(np.diag(result)[: len(p)], p, atol=1e-7)
    np.fill_diagonal(result, 0)
    return result[: len(p), : len(p)]


def styles(box, ids):
    h = (
        box.groupby("player_id")[["minutes", "ast", "rim", "fga", "reb", "fg3a"]]
        .sum()
        .reindex(ids, fill_value=0)
    )
    return np.select(
        [
            h.minutes < 60,
            h.ast / (h.minutes + 60) > 0.135,
            (h.reb / (h.minutes + 60) > 0.24) | (h.rim / (h.fga + 25) > 0.45),
            h.fg3a / (h.fga + 20) > 0.35,
        ],
        [4, 0, 1, 2],
        default=3,
    )


def pair_fit(idx, roles, n, residual):
    k = len(roles)
    a, b = idx[:, L], idx[:, R]
    key = (np.minimum(a, b) * k + np.maximum(a, b)).ravel()
    unique, inv = np.unique(key, return_inverse=True)
    i, j = divmod(unique, k)
    counts = np.bincount(inv, np.repeat(n, 10))
    totals = np.array([np.bincount(inv, np.repeat(c, 10)) for c in residual.T]).T
    code = roles[i] * 5 + roles[j]

    def pool(v):
        mat = np.bincount(code, v, minlength=25).reshape(5, 5)
        return mat + mat.T

    support = pool(counts)
    mean = np.stack([pool(t) / (support + 25000) for t in totals.T], axis=2)
    freq = support.sum(axis=0) / support.sum()
    marginal = np.einsum("ijk,j->ik", mean, freq)
    mean = mean - marginal[:, None] - marginal[None, :] + freq @ marginal
    mean[4] = 0
    mean[:, 4] = 0
    prior = mean[roles[i], roles[j]]
    post = (totals + 3500 * prior) / (counts[:, None] + 3500)

    def lookup(u, v):
        keys = np.minimum(u, v) * k + np.maximum(u, v)
        loc = np.minimum(np.searchsorted(unique, keys), len(unique) - 1)
        hit = (unique[loc] == keys) & (u != v)
        return np.where(hit[:, None], post[loc], mean[roles[u], roles[v]]), np.where(
            hit, counts[loc], 0
        )

    return lookup


def fit(hist, box):
    raw = hist[LINE].to_numpy(dtype=int)
    ids, idx = np.unique(raw.ravel(), return_inverse=True)
    idx = idx.reshape(-1, 10)
    roles = styles(box, ids)
    k = len(ids)
    n = hist.n.to_numpy(float)
    y = hist[TAGS].to_numpy(float)
    x = design(idx, k, hist.home.to_numpy())
    g, r = normal(x, y / n[:, None], n)
    coef = estimate(g, r, k, 2, penalty=2200.0)
    residual = y * 100 - n[:, None] * (x @ coef)
    atk = pair_fit(idx[:, :5], roles, n, residual)
    stop = pair_fit(idx[:, 5:], roles, n, residual)
    return pd.Index(ids), coef, atk, stop, roles


def apply(team, model, records):
    starters = team.player_id.to_numpy()
    old, new = team.before.to_numpy(), team.after.to_numpy()
    u, v = np.triu_indices(len(starters), 1)
    a = overlap(old)[u, v]
    b = overlap(new)[u, v]
    data = {c: team.iloc[0][c] for c in KEY + ["snapshot", "season"]}
    fields = {
        s + t: 0.0
        for s in ["player_o_", "player_d_", "pair_o_", "pair_d_"]
        for t in TAGS
    }
    fields.update(pair_new=0.0, pair_known=0.0)
    if model is None:
        return {**data, **fields}
    ids, coef, atk, stop, roles = model
    ix = ids.get_indexer(starters)
    pos = np.maximum(ix, 0)
    both = (ix[u] >= 0) & (ix[v] >= 0)
    info = []
    for side, lookup, base, sign in [("o", atk, 0, 1), ("d", stop, len(ids), -1)]:
        main = ((new - old) / 48 * (ix >= 0)) @ coef[base + pos] * sign
        adj, exposure = lookup(pos[u], pos[v])
        adj[~both] = 0
        exposure[~both] = 0
        # Each player appears in four pairs per lineup.
        pair = (b - a) @ adj / 4
        for tag, m, p in zip(TAGS, main, pair):
            fields["player_" + side + "_" + tag] = m
            fields["pair_" + side + "_" + tag] = p
        info.append((adj, exposure))
    total = info[0][1] + info[1][1]
    fields["pair_new"] = b @ (total == 0) / 10
    fields["pair_known"] = (b - a) @ np.log1p(total) / 10
    role = np.array(ROLES)[np.where(ix < 0, 4, roles[pos])]
    for i in np.flatnonzero((a + b) > 0.0001):
        records.append(
            [
                *list(data.values()),
                starters[u[i]],
                starters[v[i]],
                role[u[i]],
                role[v[i]],
                a[i] * 48,
                b[i] * 48,
                total[i],
                *info[0][0][i],
                *info[1][0][i],
            ]
        )
    return {**data, **fields}


def validate(test, model):
    ids, coef, atk, stop, _ = model
    idx = ids.get_indexer(test[LINE].to_numpy().ravel()).reshape(-1, 10)
    valid = (idx >= 0).all(axis=1)
    idx = idx[valid]
    g = test[valid]
    x = design(idx, len(ids), g.home.to_numpy())
    p = x @ coef
    adj = np.zeros_like(p)
    for q, look in [(idx[:, :5], atk), (idx[:, 5:], stop)]:
        effects, _ = look(q[:, L].ravel(), q[:, R].ravel())
        adj += effects.reshape(len(g), 10, -1).sum(axis=1) / 4
    n = g.n.to_numpy()
    actual = 100 * g[TAGS].to_numpy() / n[:, None]
    return [
        [
            name,
            n.sum(),
            test.n.sum(),
            np.sqrt(np.average((actual[:, j] - p[:, j]) ** 2, weights=n)),
            np.sqrt(np.average((actual[:, j] - p[:, j] - adj[:, j]) ** 2, weights=n)),
        ]
        for j, name in enumerate(TAGS)
    ]


@threadpool_limits.wrap(limits=1)
def run():
    with duckdb.connect() as d:
        d.execute("set threads=2;set timezone='UTC';set memory_limit='1200MB'")
        d.execute(f"""copy (select season,game_id,available_at,trusted,home,{",".join(LINE)},
          count(*)::integer n,sum(points)::int pts,countif(kind=0)::int turn,countif(kind=1)::int ft,
          countif(kind=2)::int three,sum(if(kind=2,points,0))::int three_pts,sum(if(kind=3,points,0))::int two_pts
          from '{CACHE}/chains.parquet' group by all order by season,game_id)
          to '{CACHE}/units.parquet' (format parquet)""")
    box = pd.read_parquet(CACHE / "box.parquet")
    rot = pd.read_csv(
        SRC / "rotation.csv", parse_dates=["move_date", "snapshot"]
    ).sort_values("player_id")
    rows = []
    audit = []
    checks = []
    for season, packages in rot.groupby("season"):
        hits = pd.read_parquet(
            CACHE / "units.parquet",
            filters=[("season", ">=", season - 1), ("season", "<=", season)],
        )
        players = box[box.season.between(season - 1, season)]
        for (arm, date), cases in packages.groupby(["arm", "snapshot"]):
            mask = (hits.available_at < date) & ((arm == "full") | hits.trusted)
            hist = hits[mask]
            prior = players[
                (players.available_at < date) & ((arm == "full") | players.trusted)
            ]
            model = fit(hist, prior) if len(hist) else None
            if date == packages.snapshot.min() and season >= 2018:
                test = hits[(hits.season == season) & (hits.available_at >= date)]
                for item in validate(test, model):
                    checks.append([season, arm, *item])
            for _, team in cases.groupby(KEY):
                data = apply(team, model, audit)
                data.update(last_seen=hist.available_at.max(), hist_n=hist.n.sum())
                rows.append(data)
        print(season, len(rows), len(audit), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "interaction_features.csv", index=False)
    cols = (
        KEY
        + [
            "snapshot",
            "season",
            "first_id",
            "second_id",
            "first_role",
            "second_role",
            "before_min",
            "after_min",
            "prior_possessions",
        ]
        + ["off_" + t for t in TAGS]
        + ["allowed_" + t for t in TAGS]
    )
    audit = pd.DataFrame(audit, columns=cols)
    audit.to_parquet(CACHE / "pairs.parquet", index=False)
    audit[(audit.after_min - audit.before_min).abs() >= 3].to_csv(
        OUT / "pair_minutes.csv", index=False, float_format="%.4f"
    )
    pd.DataFrame(
        checks,
        columns="season arm metric rated_possessions all_possessions base_rmse pair_rmse".split(),
    ).to_csv(OUT / "pair_tests.csv", index=False)


if __name__ == "__main__":
    run()
