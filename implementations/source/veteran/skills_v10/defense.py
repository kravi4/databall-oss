"""Event adjusted plus-minus and conditional team replay."""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from .base import V6, ARMS, L, T, prior, save, csv

EVENT = ["points", "rim", "three", "line", "giveaway", "repeatshot", "setup"]


def fit(h):
    ids = pd.Index(np.unique(h[L].values))
    j = ids.get_indexer(h[L].values.ravel()).reshape(-1, 10)
    n = len(ids)
    j[:, 5:] += n
    X = csr_matrix(
        (np.ones(j.size), j.ravel(), np.arange(0, j.size + 1, 10)),
        shape=(len(h), 2 * n),
    )
    y = h[EVENT].to_numpy(float)
    mu = y.mean(0)
    A = (X.T @ X).toarray()
    coef = np.linalg.solve(A + 2400 * np.eye(2 * n), X.T @ (y - mu))
    return ids, coef, mu


def score(h, state, rng):
    ids, b, mu = state
    n = len(ids)
    b = np.concatenate([b[:n], b[n:]], axis=1)
    ix = ids.get_indexer(h[L].values.ravel()).reshape(-1, 10)
    z = np.vstack([b, np.zeros(b.shape[1])])
    o = sum(z[j, :7] for j in ix[:, :5].T)
    d = sum(z[j, 7:] for j in ix[:, 5:].T)
    y = h[EVENT].to_numpy(float)
    losses = []
    for label, e in [
        ("league", 0),
        ("offense", o),
        ("defense", d),
        ("both", o + d),
        ("reverse", o - d),
        ("shuffle", o + d[rng.permutation(len(d))]),
    ]:
        pred = np.broadcast_to(mu + e, y.shape).copy()
        pred[:, 1:] = pred[:, 1:].clip(0, 1)
        losses.append([label, *((y - pred) ** 2).mean(0)])
    g = h[["game_id", "team"]].copy()
    g["defense"] = d[:, 0]
    g["offense"] = o[:, 0]
    g["interaction"] = np.sum(o[:, 1:] * d[:, 1:], axis=1)
    return g.groupby(["game_id", "team"]).sum().reset_index(), losses


def run():
    rng = np.random.default_rng(10401)
    off = pd.read_parquet(V6 / "official.parquet").rename(columns={"team_id": "team"})
    games = prior("game_replay").merge(
        off, on=["season", "game_id", "team"], validate="m:1"
    )
    rows = []
    ev = []
    frames = []
    split = []
    for arm in ARMS:
        state = None
        for y in range(2015, 2027):
            h = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
            if arm == "strict":
                h = h[h.trusted]
            if y >= 2018:
                g, loss = score(h, state, rng)
                for v in loss:
                    ev.append([arm, y, len(h), *v])
                rows.append(g.assign(season=y, arm=arm))
            f = h[h.available_at < pd.Timestamp(f"{y}-06-01", tz="UTC")]
            ids, b, mu = fit(f)
            n = len(ids)
            state = (ids, b, mu)
            u = pd.DataFrame(-100 * b[n:], columns=T[:7], index=ids)
            u["match10"] = (100 * b[:n, 1:] * b[n:, 1:]).sum(1)
            u["player_id"] = ids
            u["latest"] = f.available_at.max()
            frames.append(u.assign(season=y + 1, arm=arm))
            parts = []
            for _, t in f.groupby(pd.factorize(f.game_id)[0] % 2):
                p, m, _ = fit(t)
                q = pd.DataFrame(-100 * m[len(p) :], columns=T[:7], index=p)
                q["match10"] = (100 * m[: len(p), 1:] * m[len(p) :, 1:]).sum(1)
                parts.append(q)
            split.extend(
                [[arm, y, k, v] for k, v in parts[0].corrwith(parts[1]).items()]
            )
            print(arm, y, len(f))
    save(pd.concat(frames), "defenders")
    csv(pd.DataFrame(split, columns=["arm", "season", "metric", "r"]), "halves")
    csv(pd.DataFrame(ev, columns=["arm", "season", "n", "model", *EVENT]), "events")
    g = games.merge(
        pd.concat(rows), on=["arm", "season", "game_id", "team"], validate="1:1"
    )
    assert len(g) == len(games)
    g["reverse"] = 2 * g.epv - g.expected
    g["def10"] = g.epv + g.defense
    g["scale"] = g.epv
    g["adapt"] = g.epv
    stats = []
    for (arm, y), x in g.groupby(["arm", "season"]):
        t = g[(g.arm == arm) & (g.season < y)]

        def design(v):
            return np.stack([v.defense, v.interaction, v.offense, v.pace / 100], 1)

        if len(t):
            X = design(t)
            Y = (t.pts - t.epv).values
            b = np.linalg.solve(X.T @ X + len(t) * np.eye(4), X.T @ Y)
            g.loc[x.index, "adapt"] += design(x) @ b
            slope = t.defense @ Y / (t.defense @ t.defense + len(t))
            g.loc[x.index, "scale"] += slope * x.defense
        x = g.loc[x.index].sort_values("game_id")
        assert x.groupby("game_id").size().eq(2).all()
        for k in ["baseline", "epv", "expected", "reverse", "def10", "scale", "adapt"]:
            e = (x[k] - x.pts).to_numpy().reshape(-1, 2)
            c = e.mean(1)
            d = (e[:, 0] - e[:, 1]) / 2
            assert np.isclose((e**2).mean(), (c * c + d * d).mean())
            stats.append(
                [
                    arm,
                    y,
                    k,
                    len(e),
                    e.mean(),
                    np.sqrt((e**2).mean()),
                    np.sqrt((c * c).mean()),
                    2 * np.sqrt((d * d).mean()),
                ]
            )
    g["opponent"] = g.groupby(["arm", "game_id"]).team.transform("sum") - g.team
    save(g, "official_games")
    csv(
        pd.DataFrame(
            stats, columns="arm season model games bias rmse common margin".split()
        ),
        "margins",
    )


if __name__ == "__main__":
    run()
