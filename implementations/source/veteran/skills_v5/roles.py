"""Conditional shock cohorts. Current absences and attempts define membership only."""

import numpy as np
import pandas as pd
from .data import OUT, ARMS, require, cutoffs, attach
from .model import load, ALL
from .matchups import older
from .roster import net


def make_cases(g):
    g = g.sort_values("game_date")
    games = g.game_id.unique()
    players = np.sort(g.player_id.unique())

    def mat(k):
        return (
            g.pivot(index="game_id", columns="player_id", values=k)
            .reindex(index=games, columns=players)
            .fillna(0)
            .to_numpy(float)
        )

    def previous(x):
        c = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
        return c[10:-1] - c[:-11]

    minutes = mat("minutes")
    pra = mat("pra")
    fga = mat("fga")
    usage = fga / np.maximum(fga.sum(1, keepdims=True), 1)
    load = previous(minutes) / 10
    active = (minutes[10:] > 0) & (previous(minutes > 0) >= 6) & (load >= 10)
    importance = np.argsort(-load, axis=1)
    key = importance[:, :2]
    absent = (minutes[10:] == 0) & (load >= 25) & (previous(minutes > 0) >= 8)
    missed = np.take_along_axis(absent, key, axis=1).any(1)
    expand = usage[10:] - previous(usage) / 10 >= 0.05
    i, j = np.where(active & (missed[:, None] | expand))
    # Project a typical high-minute unit. For the removal task drop the absent star.
    info = g.drop_duplicates("game_id").iloc[i + 10]
    out = (
        info[["game_id", "team_id", "season", "game_date", "available_at"]]
        .copy()
        .reset_index(drop=True)
    )
    out["player_id"] = players[j]
    out["removal"] = missed[i]
    out["expansion"] = expand[i, j]
    out["anchor"] = previous(pra)[i, j] / 10
    out["actual"] = pra[i + 10, j]
    for kind in ["removal", "expansion"]:
        w = load[i].copy()
        if kind == "removal":
            rows = np.arange(len(w))[:, None]
            w[rows, key[i]] = np.where(absent[i[:, None], key[i]], -1, w[rows, key[i]])
        w[np.arange(len(i)), j] = -2
        peers = players[np.argsort(-w, axis=1)[:, :4]]
        for k in range(4):
            out[kind + str(k)] = peers[:, k]
    return out.rename(columns={"game_date": "cutoff", "available_at": "label_at"})


def main():
    obs = pd.read_parquet(OUT / "observed.parquet")
    p = pd.read_parquet(OUT / "profiles.parquet")
    refs = older(p)
    for arm in ARMS:
        data = obs if arm == "full" else obs[obs.trusted]
        selected = []
        for (y, team), g in data[data.season >= 2016].groupby(["season", "team_id"]):
            selected.append(make_cases(g))
        t = pd.concat(selected, ignore_index=True).assign(arm=arm, weight=1.0)
        for y, g in t.groupby("season"):
            g = cutoffs(g.copy(), p[p.season == y])
            m, x, meta = load(p, y, arm)
            require(pd.Timestamp(meta["through"]) < g.cutoff.min(), "date")
            for kind in ["removal", "expansion"]:
                a = g[g[kind]].copy()
                ix = attach(a, p, ["player_id"] + [kind + str(i) for i in range(4)])
                a["supported"] = (ix[:, 0] > 0) & ((ix > 0).sum(1) >= 4)
                if not len(a):
                    continue
                v = net(m, x, ix)
                null = ix.copy()
                null[:, 0] = 0
                a[ALL] = v - net(m, x, null)
                for version, values in refs.items():
                    f = np.column_stack([values[ix[:, 0]], values[ix[:, 1:]].mean(1)])
                    for j, col in enumerate(f.T):
                        a[version + str(j)] = col
                a.to_parquet(OUT / f"{kind}_{arm}_{y}.parquet", index=False)
        print(arm, len(t), flush=True)


if __name__ == "__main__":
    main()
