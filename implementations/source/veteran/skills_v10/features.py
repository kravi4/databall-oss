"""Lagged opportunity state and roster composition."""

import numpy as np
import pandas as pd
from .base import ARMS, ALL, KEY, L, TEAM, V5, U, V, read, prior, old, save, csv

A = np.array([[0.82, 0.15, 0.03], [0.09, 0.83, 0.08], [0.03, 0.08, 0.89]])
E = np.array([[0.90, 0.08, 0.02], [0.18, 0.76, 0.06], [0.04, 0.16, 0.80]])


def filtered(g):
    g = g.sort_values(["player_id", "game_date"]).reset_index(drop=True)
    p = g.groupby("player_id")
    ids = pd.Index(g.player_id.unique())
    a = np.tile([0.2, 0.5, 0.3], (len(ids), 1))
    state = np.zeros(len(g))
    fatigue = np.zeros(len(ids))
    load = np.zeros(len(g))
    m = g.minutes.fillna(0).clip(0, 48).to_numpy(float)
    obs = np.where(g.starter.fillna(False), 2, (m > 0) * 1)
    days = p.game_date.diff().dt.days.fillna(10).to_numpy()
    known = g.played.notna().to_numpy()
    for _, x in g.groupby(p.cumcount()):
        i = x.index.to_numpy()
        j = ids.get_indexer(x.player_id)
        r = a[j] @ A
        state[i] = 1 - r @ E[:, 0]
        e = np.where(known[i, None], E[:, obs[i]].T, 1)
        post = r * e
        a[j] = post / post.sum(1, keepdims=True)
        load[i] = fatigue[j] * np.exp(-days[i] / 3)
        fatigue[j] = load[i] + m[i]
    g["m"] = m
    g["load"] = load
    g["forecast"] = state
    g["on"] = (m > 0) * 1
    g["known"] = known
    g["s"] = g.starter.fillna(False).astype(float)
    g["persistence"] = p.on.shift().fillna(0.7)
    g["chain"] = g.on * p.on.shift().fillna(0)
    g["last"] = p.cumcount(ascending=False) < 10
    g["floor"] = np.where(m > 0, g.pra.fillna(0).to_numpy(float), 0)
    h = p.size().to_frame("n")
    h["avail10"] = 1 - (a @ A) @ E[:, 0]
    h["trend10"] = g[g["last"]].groupby("player_id").m.mean() - p.m.mean()
    h["start10"] = (p.s.sum() + 1) / (h.n + 3)
    h["fatigue10"] = p.load.mean()
    h["continuity10"] = (p.chain.sum() + 2) / (p.on.sum() + 4)
    h["risk10"] = p.floor.std().fillna(0)
    h["floor10"] = p.floor.quantile(0.2)
    g["avg"] = p.on.transform(
        lambda x: (x.cumsum().shift().fillna(0) + 4) / (np.arange(len(x)) + 6)
    )
    return h.reset_index(), g


def prepare():
    o = prior("observed")
    d = read("defenders")
    frames = []
    rows = []
    halves = []
    for arm in ARMS:
        for y, h in o.groupby("season"):
            g = h[h.available_at < pd.Timestamp(f"{y}-06-01", tz="UTC")]
            if arm == "strict":
                g = g[g.trusted]
            u, f = filtered(g)
            frames.append(u.assign(arm=arm, season=y + 1))
            for label, z in [("all", f), ("known", f[f.known])]:
                rows.append(
                    [
                        arm,
                        y,
                        label,
                        len(z),
                        z.on.mean(),
                        *[
                            (z.on - z[k]).pow(2).mean()
                            for k in ["forecast", "persistence", "avg"]
                        ],
                    ]
                )
            x, y2 = [
                filtered(v)[0].set_index("player_id")
                for _, v in f.groupby(f.groupby("player_id").cumcount() % 2)
            ]
            halves.extend(
                [[arm, y, k, a] for k, a in x[U + V].corrwith(y2[U + V]).items()]
            )
            print(arm, y)
    p = pd.concat(frames).merge(d, on=KEY, how="left", validate="1:1")
    csv(
        pd.DataFrame(
            rows,
            columns="arm season mask n active filter10 persistence expanding".split(),
        ),
        "filter_scores",
    )
    csv(pd.DataFrame(halves, columns="arm season metric r".split()), "usage_halves")
    save(p, "profiles")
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
