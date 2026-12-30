import numpy as np
from scipy.sparse import csr_matrix
from .base import V5, V6, L, TEAM, KEY, ALL, ARMS, old, save, read, parent, csv, pd


def actions(z):
    z = z.sort_values(["game_id", "team", "source_row"]).reset_index(drop=True)
    key = ["game_id", "team"]
    z["act"] = np.select(
        [z.giveaway.eq(1), z.three.eq(1), z.rim.eq(1), z.line.eq(1)], [0, 1, 2, 3], 4
    )
    z["lag"] = z.groupby(key).act.shift().fillna(-1)
    z["rep"] = z.act.eq(z.lag) * 1.0
    z["reward"] = z.points.astype(float)
    z["last"] = z.groupby(key).reward.shift().fillna(0)
    z["prevrep"] = z.groupby(key).rep.shift().fillna(0)
    z["after"] = z.prevrep * (z.reward - 1.1)
    return z


def profile(z, g):
    ids, ix = np.unique(z[L].values.flatten(), return_inverse=True)
    n = len(ids)
    ix = ix.reshape(-1, 10)
    ix[:, 5:] += n
    a = csr_matrix(
        (np.ones(ix.size), ix.flatten(), np.arange(0, ix.size + 1, 10)),
        shape=(len(z), 2 * n),
    )
    y = np.c_[z.reward, z.three.fillna(0).astype(float), z.after]
    w = np.where(z.trusted, 1.0, 0.5)
    y -= np.average(y, axis=0, weights=w)
    gram = (a.T @ a.multiply(w[:, None])).toarray()
    b = np.linalg.solve(gram + 800 * np.eye(2 * n), a.T @ (w[:, None] * y)) * 100
    p = pd.DataFrame(
        np.c_[b[:n, 0], -b[n:, 0], b[:n, 1], -b[n:, 1], b[:n, 2], -b[n:, 2]],
        index=pd.Index(ids, name="player_id"),
        columns=ALL[:6],
    )
    g = g[g.known].copy()
    g["teammates"] = (
        g.groupby(["game_id", "team_id"]).active.transform("sum") - g.active
    )
    g["others"] = g.groupby(["game_id", "team_id"]).pra.transform("sum") - g.pra.fillna(
        0
    )
    for k, x, y0, d in [
        ("role12", "m", "pra", 600),
        ("fatigue12", "mid", "m", 4000),
        ("depth12", "teammates", "m", 30),
        ("lift12", "m", "others", 600),
    ]:
        h = g[[x, y0]].fillna(0)
        u = h - h.groupby(g.player_id).transform("mean")
        p[k] = (u[x] * u[y0]).groupby(g.player_id).sum() / (
            (u[x] ** 2).groupby(g.player_id).sum() + d
        )
    return p


def prepare():
    history = parent("history")
    out = []
    stats = []
    sides = []
    for y in range(2015, 2027):
        data = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
        freeze = pd.Timestamp(f"{y}-06-01", tz="UTC")
        for arm in ARMS:
            z = actions(data if arm == "full" else data[data.trusted])
            h = history.query("season==@y and arm==@arm and available_at<@freeze")
            sides.append(
                z.groupby(["game_id", "team"])
                .agg(
                    season=("season", "first"),
                    closed=("available_at", "max"),
                    home=("home", "first"),
                    rate=("reward", "mean"),
                    rep=("rep", "mean"),
                    three=("three", "mean"),
                    after=("after", "mean"),
                    n=("rep", "size"),
                )
                .reset_index()
                .assign(arm=arm)
            )
            z = z[z.available_at < freeze]
            p = profile(z, h)
            out.append(
                p.reset_index().assign(
                    season=y + 1,
                    arm=arm,
                    latest=max(z.available_at.max(), h.available_at.max()),
                )
            )
            halves = [
                profile(v, h[h.game_id.isin(v.game_id)])
                for _, v in z.groupby(pd.factorize(z.game_id)[0] % 2)
            ]
            stats.extend(
                [[y, arm, k, r] for k, r in halves[0].corrwith(halves[1]).items()]
            )
        print(y, flush=True)
    p = pd.concat(out)
    save(p, "profiles")
    save(pd.concat(sides), "sides")
    csv(pd.DataFrame(stats, columns=["season", "arm", "metric", "split"]), "halves")
    roster(p)


def roster(p):
    r = old("rotations")[TEAM + ["player_id", "before", "after", "cutoff"]].merge(
        p, on=KEY, how="left", validate="m:1"
    )
    assert (r.latest.isna() | (r.latest < r.cutoff)).all()
    r[ALL] = (
        r[ALL]
        .fillna(
            p.groupby(["arm", "season"])[ALL]
            .mean()
            .reindex(pd.MultiIndex.from_frame(r[["arm", "season"]]))
            .set_axis(r.index)
        )
        .mul((r.after - r.before) / 48, axis=0)
    )
    save(r.groupby(TEAM)[ALL].sum().reset_index(), "team")


def lineup(arm):
    u = read("profiles").query("arm==@arm")
    g = pd.read_parquet(
        V5.parent / f"games_{arm}.parquet",
        columns=["season", "team", "game_id", "unseen", "novel", "weight", *L],
    )
    blocks = []
    for y, z in g[g.season >= 2018].groupby("season"):
        b = u[u.season == y].set_index("player_id")[ALL]
        a = np.zeros((len(z), len(ALL)))
        for i, k in enumerate(L):
            a += (1 if i < 5 else -1) * b.reindex(z[k]).fillna(0).to_numpy(dtype=float)
        z = z.copy()
        z[ALL] = a
        blocks.append(z)
    a = pd.concat(blocks)
    for target, mask in [("unseen", a.unseen), ("opponent", a.novel.eq(True))]:
        keys = ["game_id", "team"] + (L[:5] if target == "unseen" else [])
        f = a[mask].copy()
        f[ALL] = f[ALL].mul(f.weight, axis=0)
        t = f.groupby(keys)[ALL + ["weight"]].sum()
        save(t[ALL].div(t.weight, axis=0).reset_index(), target + "_" + arm)


if __name__ == "__main__":
    prepare()
    for arm in ARMS:
        lineup(arm)
