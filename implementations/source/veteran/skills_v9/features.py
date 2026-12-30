"""Lagged game moments and absorbing shot-cycle proxies."""

import duckdb
import numpy as np
import pandas as pd
from .base import B, ROOT, V5, KEY, Q, TEAM, ALL, L, ARMS, save, read, old


def raw():
    db = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    db.execute("set threads=3; set timezone='UTC'")
    z = db.execute(
        """select game_id,team_id,player_id,played,starter,reason,pts,ast,reb,fg3a,fg3m,fgm,tov,fta,ftm from player_games where competition='regular_season'"""
    ).df()
    o = pd.read_parquet(V5.parent / "observed.parquet")
    h = o.merge(z, on=["game_id", "team_id", "player_id"], validate="1:1")
    assert len(h) == len(o) and h.game_id.nunique() == 14439
    h.groupby(
        ["season", h.reason.fillna("unknown"), "played"], dropna=False
    ).size().to_csv(B / "absence.csv")
    save(h, "observed")
    print(h.groupby("played").minutes.agg(["size", "count"]))
    db.close()
    return h


def moments(g):
    g = g.sort_values(["player_id", "game_date"]).copy()
    g["m"] = g.minutes.fillna(0).clip(0, 48)
    g["y"] = g.pra.fillna(0)
    g["d"] = g.m.gt(0).astype(float)
    g["r"] = g.y / g.m.clip(lower=1)
    g["u"] = g.fga.fillna(0) / g.m.clip(lower=1)
    g["next"] = g.groupby("player_id").m.shift(-1)
    g["dr"] = g.r * g.d
    g["turn"] = g.tov.fillna(0)
    g["two"] = g.fga - g.fg3a
    g["two_m"] = g.fgm - g.fg3m
    p = g.groupby("player_id")
    a = p[
        ["m", "y", "d", "fga", "two", "two_m", "turn", "fg3m", "fg3a", "fta", "ftm"]
    ].sum()
    a["n"] = p.size()
    a["chance"] = (a.d + 4) / (a.n + 6)
    a["active"] = (a.m + 80) / (a.d + 4)
    a["rate"] = (a.y + 80) / (a.m + 140)
    a["volatility"] = p.m.std().fillna(0)
    v = g[g.d > 0].copy()
    for k in ["m", "u", "r", "next"]:
        v["c" + k] = v[k] - v.groupby("player_id")[k].transform("mean")
    for name, x, y, lam in [
        ("covariance", "m", "r", 0),
        ("elasticity", "m", "r", 500),
        ("usage_response", "u", "r", 0.5),
        ("feedback", "r", "next", 2),
    ]:
        num = (v["c" + x] * v["c" + y]).groupby(v.player_id).sum()
        den = (
            a.d + 12
            if name == "covariance"
            else (v["c" + x] ** 2).groupby(v.player_id).sum() + lam
        )
        a[name] = (num / den).fillna(0)
    a.elasticity *= a.active / a.rate
    a["touches9"] = (a.fga + 0.44 * a.fta + a.turn + 40) / (a.m + 100)
    a["spacing9"] = (a.fg3a + 9) / (a.fga + 25)
    a["p2"] = (a.two_m + 26) / (a.two + 50)
    a["p3"] = (a.fg3m + 35) / (a.fg3a + 100)
    a["pft"] = (a.ftm + 38) / (a.fta + 50)
    a["turn9"] = (a.turn + 7) / (a.fga + a.turn + 0.44 * a.fta + 50)
    a["free9"] = (0.44 * a.fta + 5) / (a.fga + 0.44 * a.fta + 50)
    a["latest9"] = p.available_at.max()
    return a.reset_index()


def prepare():
    o = raw()
    frames = []
    split = []
    for y in range(2016, 2027):
        f = o[
            (o.season == y - 1)
            & (o.available_at < pd.Timestamp(f"{y - 1}-06-01", tz="UTC"))
        ]
        for arm in ARMS:
            g = f[f.trusted] if arm == "strict" else f
            u = moments(g).assign(arm=arm, season=y)
            frames.append(u)
            h = (
                g.sort_values("game_date")
                .groupby("player_id")
                .cumcount()
                .reindex(g.index)
                % 2
            )
            split.append(
                moments(g[h == 0])
                .merge(moments(g[h == 1]), on="player_id", suffixes=("", "_b"))
                .assign(arm=arm, season=y)
            )
    r = pd.concat(split)
    out = []
    for (arm, b), z in r.groupby(
        ["arm", pd.cut(r.d + r.d_b, [0, 10, 30, 60, 100], labels=False)]
    ):
        for k in Q + ["touches9", "spacing9"]:
            out.append([arm, b, k, len(z), z[k].corr(z[k + "_b"])])
    pd.DataFrame(out, columns="arm bin metric n reliability".split()).to_csv(
        B / "split.csv", index=False
    )
    p = pd.concat(frames).merge(
        old("states")[KEY + ["b_points", "a_repeatshot"]],
        on=KEY,
        how="left",
        validate="1:1",
    )
    p["prevention9"] = p.b_points.fillna(0)
    p["continuation9"] = (0.23 + p.a_repeatshot.fillna(0) / 100).clip(0.1, 0.4)
    s = p.spacing9
    miss = 1 - (1 - s) * p.p2 - s * p.p3
    p["epv9"] = (
        (1 - p.turn9)
        * ((1 - p.free9) * (2 * (1 - s) * p.p2 + 3 * s * p.p3) + p.free9 * 2 * p.pft)
        / (1 - (1 - p.turn9) * (1 - p.free9) * miss * p.continuation9)
    )
    p[ALL] = p[ALL].astype(float)
    save(p, "profiles")


def mix(f, m):
    m = np.asarray(m)
    w = m * f.touches9.to_numpy(dtype=float)
    w = w / w.sum()
    d = m / 48
    a = d @ f[ALL].to_numpy(dtype=float)
    a[len(Q)] = w @ f.epv9
    a[len(Q) + 2] = (w**2).sum()
    a[len(Q) + 3] = w @ f.spacing9
    a[len(Q) + 4] = w @ f.continuation9
    return a


def roster():
    p = read("profiles")
    r = old("rotations")[TEAM + ["player_id", "before", "after", "cutoff"]].merge(
        p, on=KEY, how="left", validate="m:1"
    )
    assert (r.latest9.isna() | (r.latest9 < r.cutoff)).all()
    r[ALL] = r[ALL].fillna(r.groupby(["arm", "season"])[ALL].transform("mean"))
    rows = []
    for key, g in r.groupby(TEAM):
        if min(g.before.sum(), g.after.sum()) < 1:
            continue
        rows.append([*key, *(mix(g, g.after) - mix(g, g.before))])
    save(pd.DataFrame(rows, columns=TEAM + ALL), "team")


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
    roster()
    for arm in ARMS:
        lineup(arm)
