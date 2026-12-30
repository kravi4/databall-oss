"""Prior-year defensive contexts, participation filtering and zero-inclusive risk."""

import numpy as np
import pandas as pd
from .base import prior, KEY, V5, V6, read, old, save, csv, TEAM, L, T, U, V, ALL, ARMS

A = np.array(
    [
        [0.82, 0.09, 0.06, 0.02, 0.01],
        [0.18, 0.5, 0.2, 0.1, 0.02],
        [0.06, 0.09, 0.63, 0.18, 0.04],
        [0.04, 0.03, 0.12, 0.71, 0.1],
        [0.03, 0.01, 0.02, 0.07, 0.87],
    ]
)
E = np.array(
    [
        [0.96, 0.02, 0.01, 0.005, 0.005],
        [0.28, 0.48, 0.16, 0.06, 0.02],
        [0.27, 0.22, 0.36, 0.13, 0.02],
        [0.06, 0.05, 0.31, 0.47, 0.11],
        [0.025, 0.005, 0.02, 0.05, 0.9],
    ]
)


def filter5(g):
    g = g.sort_values(["player_id", "game_date"]).reset_index(drop=True)
    p = g.groupby("player_id")
    idx = pd.factorize(g.player_id)[0]
    state = np.tile([0.15, 0.1, 0.25, 0.25, 0.25], (idx.max() + 1, 1))
    m = g.minutes.fillna(0).clip(0, 48).to_numpy(float)
    obs = np.where(
        g.starter.fillna(False), 4, (m > 0).astype(int) + (m >= 10) + (m >= 22)
    )
    days = p.game_date.diff().dt.days.fillna(30).values
    known = g.played.notna().values
    forecast = np.zeros(len(g))
    loads = np.zeros((len(g), 3))
    acc = np.zeros((len(state), 3))
    for _, v in g.groupby(p.cumcount()):
        i = v.index.to_numpy()
        j = idx[i]
        a = state[j] @ A
        forecast[i] = 1 - a @ E[:, 0]
        post = a * np.where(known[i, None], E[:, obs[i]].T, 1)
        state[j] = post / post.sum(1, keepdims=True)
        loads[i] = acc[j] * np.exp(-days[i, None] / [1, 3, 10])
        acc[j] = loads[i] + m[i, None]
    g[["short", "mid", "long"]] = loads
    g["active11"] = forecast
    g["active"] = (m > 0) * 1
    g["m"] = m
    g["known"] = known
    g["endprob"] = (1 - state @ A @ E[:, 0])[idx]
    return g


def profile(g):
    g = g.copy()
    g["z"] = g.pra.fillna(0).where(g.active.eq(1), 0)
    g["work"] = g.short - g.long / 10
    g["bench"] = g.groupby(["game_id", "team_id"]).active.transform("sum")
    g["disruption"] = g.groupby("player_id").m.diff().abs()
    p = g.groupby("player_id")
    x = p.m.mean().to_frame("minutes")
    x["active11"] = p.endprob.last()
    x["load11"] = p.work.mean()
    x["recovery11"] = (
        g[g.mid <= 20]
        .groupby("player_id")
        .m.mean()
        .sub(g[g.mid > 20].groupby("player_id").m.mean())
        .fillna(0)
    )
    x["coach11"] = p.bench.mean()
    x["down11"] = p.z.quantile(0.1) - p.z.mean()
    x["upside11"] = p.z.quantile(0.9) - p.z.mean()
    x["rate11"] = (p.z.sum() + 40) / (p.m.sum() + 60)
    x["stable11"] = p.disruption.mean().fillna(0)
    return x[U + V]


def defend(g):
    ids, j = np.unique(g[L[5:]].values.ravel(), return_inverse=True)
    x = pd.DataFrame(index=pd.Index(ids, name="player_id"))
    for k, s in [
        ("quick11", g.quick.eq(1)),
        ("set11", g.quick.eq(0)),
        ("rimshare11", g.rim.notna()),
    ]:
        y = g.rim if k == "rimshare11" else g.points
        z = np.where(s, y[s].mean() - y, 0)
        x[k] = (
            100
            * np.bincount(j, weights=np.repeat(z, 5))
            / (np.bincount(j, weights=np.repeat(s.values.astype(float), 5)) + 800)
        )
    x["context11"] = (x.quick11 - x.set11).abs()
    return x[T]


def prepare():
    o = prior("observed")
    allp = []
    halves = []
    games = []
    summ = []
    from veteran.skills_v10.features import filtered

    for y, h in o.groupby("season"):
        end = pd.Timestamp(str(y) + "-06-01", tz="UTC")
        z = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
        for arm in ARMS:
            f = h[h.available_at.lt(end)]
            v = z if arm == "full" else z[z.trusted]
            if arm == "strict":
                f = f[f.trusted]
            g = filter5(f)
            g["v10"] = filtered(f)[1].forecast
            games.append(
                g[
                    [
                        "game_id",
                        "team_id",
                        "season",
                        "player_id",
                        "game_date",
                        "available_at",
                        "known",
                        "active",
                        "m",
                        "short",
                        "mid",
                        "long",
                        "active11",
                        "v10",
                        "pra",
                        "starter",
                    ]
                ].assign(arm=arm)
            )
            r = v[v.available_at.lt(end)]
            a = (
                profile(g)
                .join(defend(r))
                .reset_index()
                .assign(
                    season=y + 1,
                    arm=arm,
                    latest=max(f.available_at.max(), r.available_at.max()),
                )
            )
            allp.append(a)
            for fn, data in [(profile, g), (defend, r)]:
                # split by game, recompute participation states independently
                w = [
                    fn(filter5(b) if fn == profile else b)
                    for _, b in data.groupby(pd.factorize(data.game_id)[0] % 2)
                ]
                halves.extend([[arm, y, k, u] for k, u in w[0].corrwith(w[1]).items()])
            if y >= 2018:
                p = (
                    pd.concat(allp)
                    .query("arm==@arm and season==@y")
                    .set_index("player_id")
                )
                vals = (
                    p.reindex(v[L[5:]].values.ravel())[T]
                    .fillna(0)
                    .values.reshape(len(v), 5, 4)
                    .mean(1)
                )
                summ.append(
                    v[["game_id", "team"]]
                    .assign(
                        context=np.sum(vals[:, :2] * [0.2, 0.8], axis=1) / 100,
                        arm=arm,
                        season=y,
                    )
                    .groupby(["game_id", "team", "arm", "season"], as_index=False)
                    .context.sum()
                )
            print(y, arm, flush=True)
    p = pd.concat(allp)
    save(p, "profiles")
    save(pd.concat(games), "history")
    save(pd.concat(summ), "context")
    t = pd.DataFrame(halves, columns=["arm", "season", "metric", "r"])
    csv(t[t.metric.isin(T)], "halves")
    csv(t[~t.metric.isin(T)], "usage_halves")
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
