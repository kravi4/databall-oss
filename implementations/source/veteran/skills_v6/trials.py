"""Origin teammates at movement dates. Controls may subsequently leave."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from .base import ROOT, OUT, ARMS, save, require

X = ["minutes", "pra", "shots", "played", "sd", "trend"]


def arrivals():
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    for k in ["cutoff", "move_date", "event_date", "label_at"]:
        p[k] = pd.to_datetime(p[k], utc=True, format="mixed")
    return p[~p.released].copy()


def data():
    o = pd.read_parquet(ROOT / "var/skills_v5/observed.parquet")
    o["played"] = 1.0 * o.minutes.gt(0)
    o["injury"] = o.injury.fillna(False).astype(float)
    teams = {}
    for k, z in o.groupby("team_id"):
        dates = z.drop_duplicates("game_id").sort_values("game_date")
        ids = np.sort(z.player_id.unique())
        m = np.stack(
            [
                z.pivot(index="game_id", columns="player_id", values=a)
                .reindex(index=dates.game_id, columns=ids)
                .fillna(0)
                .to_numpy(float)
                for a in ["minutes", "pra", "fga", "played", "injury"]
            ],
            2,
        )
        teams[k] = (dates.reset_index(drop=True), ids, m)
    return teams


def build(p, teams):
    rows = []
    for (arm, date, origin), g in p.groupby(["arm", "event_date", "origin"]):
        if origin not in teams:
            continue
        d, ids, m = teams[origin]
        idx = np.flatnonzero(
            (d.available_at < date)
            & (d.game_date >= date - pd.Timedelta(days=240))
            & (d.trusted if arm == "strict" else True)
        )[-20:]
        if len(idx) < 20:
            continue
        pre = m[idx]
        pre10 = pre[-10:]
        moves = dict(zip(g.player_id, g.team_id))
        candidates = np.where(pre10[:, :, 3].sum(0) >= 4)[0]
        if not set(ids[candidates]).intersection(moves):
            continue
        for i in candidates:
            player = ids[i]
            dest = moves.get(player, origin)
            if dest not in teams:
                continue
            dates, players, t = teams[dest]
            after = np.flatnonzero(dates.game_date > date)[:25]
            if len(after) < 25:
                continue
            z = pre10[:, i, :]
            obs = (
                t[after, np.where(players == player)[0][0]]
                if player in players
                else np.zeros((25, 5))
            )
            rows.append(
                [
                    arm,
                    int(g.season.iloc[0]),
                    origin,
                    date,
                    player,
                    dest,
                    int(player in moves),
                    d.available_at.iloc[idx[-1]],
                    dates.available_at.iloc[after[-1]],
                    *z[:, :4].mean(0),
                    z[:, 1].std(),
                    z[-5:, 1].mean() - z[:5, 1].mean(),
                    pre[:10, i, 1].mean(),
                    *[obs[:h, 1].mean() for h in (5, 10, 15, 25)],
                    obs[:, 0].mean(),
                    obs[:, 3].mean(),
                ]
            )
    f = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "season",
            "origin",
            "cutoff",
            "player_id",
            "destination",
            "move",
            "through",
            "label_at",
            *X,
            "lead",
            "post5",
            "post10",
            "post15",
            "post25",
            "postmin",
            "appearance",
        ],
    )
    keys = ["arm", "origin", "cutoff"]
    f = f[f.groupby(keys).move.transform("nunique") == 2].reset_index(drop=True)
    require(
        (f.through < f.cutoff).all() and (f.label_at > f.cutoff).all(), "trial date"
    )
    return f


def nuisance(t, h, cols, outcomes):
    mean = t[cols].mean()
    sd = t[cols].std().clip(lower=1e-5)
    a = (t[cols] - mean) / sd
    b = (h[cols] - mean) / sd
    prop = LogisticRegression(C=0.2).fit(a, t.move).predict_proba(b)[:, 1]
    mu = [
        Ridge(alpha=20).fit(a[t.move == v], t.loc[t.move == v, outcomes]).predict(b)
        for v in [0, 1]
    ]
    return prop, *mu


def pseudo(y, a, e, u, v):
    return v - u + a * (y - v) / e - (1 - a) * (y - u) / (1 - e)


def diagnostics(f, arm):
    outcomes = ["post5", "post10", "post15", "post25", "postmin", "appearance", "lead"]
    blocks = []
    pairs = []
    for y in range(2018, 2027):
        h = f[f.season == y].copy()
        if h.empty:
            continue
        t = f[(f.season < y) & (f.label_at < h.cutoff.min())]
        if t.move.sum() < 20:
            continue
        prop, u, v = nuisance(t, h, X, outcomes)
        h["prop"] = prop
        h["trained"] = t.label_at.max()
        h["overlap"] = np.where(h.move == 1, 1 - prop, prop)
        for j, k in enumerate(outcomes):
            h["dr_" + k] = pseudo(h[k], h.move, prop.clip(0.02, 0.98), u[:, j], v[:, j])
            h["contrast_" + k] = v[:, j] - u[:, j]
        scale = t[X].std().clip(lower=0.001)
        for _, z in h.groupby(["cutoff", "origin"]):
            ctrl = z[z.move == 0]
            for i in z.index[z.move == 1]:
                dist = ((ctrl[X] - z.loc[i, X].astype(float)) / scale).pow(2).sum(
                    1
                ) ** 0.5
                j = dist.idxmin()
                pairs.append(
                    [
                        arm,
                        y,
                        i,
                        j,
                        dist.loc[j],
                        *[
                            z.loc[i, k] - z.loc[j, k]
                            for k in ["lead", "pra", *outcomes[:-1]]
                        ],
                    ]
                )
        blocks.append(h)
    a = pd.concat(blocks)
    a["row_id"] = a.index
    pairs = pd.DataFrame(
        pairs,
        columns=[
            "arm",
            "season",
            "treated",
            "control",
            "distance",
            "lead",
            "pra",
            *outcomes[:-1],
        ],
    )
    save(a, "risk_" + arm)
    save(pairs, "matches_" + arm)
    rows = []
    for k in X + outcomes:
        u = a[a.move == 1]
        v = a[a.move == 0]
        gap = u[k].mean() - v[k].mean()
        scale = np.sqrt((u[k].var() + v[k].var()) / 2)
        diff = np.average(u[k], weights=u.overlap) - np.average(v[k], weights=v.overlap)
        rows.append([arm, k, gap, diff, gap / scale, diff / scale])
    pd.DataFrame(
        rows, columns="arm measure raw overlap smd adjusted_smd".split()
    ).to_csv(OUT / f"balance_{arm}.csv", index=False)
    estim = []
    for k in outcomes:
        for name, z in [("all", a), ("common", a[a.prop.between(0.05, 0.95)])]:
            annual = z.groupby("season")["dr_" + k].agg(["sum", "size"]).to_numpy()
            draws = np.random.default_rng(619).integers(
                0, len(annual), (5000, len(annual))
            )
            totals = annual[draws].sum(1)
            w = z.overlap
            estim.append(
                [
                    arm,
                    k,
                    name,
                    len(z),
                    z.move.sum(),
                    w.sum() ** 2 / (w @ w),
                    z["dr_" + k].mean(),
                    *np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]),
                    pairs[k].mean(),
                    (pairs[k] - pairs.pra).mean()
                    if k.startswith("post") and k != "postmin"
                    else np.nan,
                ]
            )
    pd.DataFrame(
        estim,
        columns="arm outcome sample n treated overlap_ess aipw low high paired paired_change".split(),
    ).to_csv(OUT / f"trials_{arm}.csv", index=False)
    print(arm, len(a), a.move.sum(), a.groupby("season").move.sum().to_dict())


def run():
    p = arrivals()
    teams = data()
    f = build(p, teams)
    save(f, "eligibility")
    for arm in ARMS:
        diagnostics(f[f.arm == arm], arm)


if __name__ == "__main__":
    run()
