"""Build game statistics and isolated substitution contrasts."""

import numpy as np
import pandas as pd
from veteran.skills_v2.build import ROOT, LINE, YEARS, require

OUT = ROOT / "var/skills_v3"
HERE = ROOT / "veteran/skills_v3"
V2 = ROOT / "var/skills_v2/bench"
NAMES = ["attribution", "interaction", "scheme", "latent", "substitution"]


def swaps(c):
    # Orient both units to home, independent of current ball possession.
    o = c[LINE[:5]].to_numpy(int)
    d = c[LINE[5:]].to_numpy(int)
    home = c.home.to_numpy(bool)
    h = np.sort(np.where(home[:, None], o, d), axis=1)
    a = np.sort(np.where(home[:, None], d, o), axis=1)
    lineup = np.column_stack([h, a])
    boundary = c.game_id.ne(c.game_id.shift()) | c.q.ne(c.q.shift())
    change = (lineup != np.roll(lineup, 1, axis=0)).any(1)
    stint = (change | boundary.to_numpy()).cumsum()
    i = np.arange(6, len(c) - 2)
    i = i[
        (stint[i - 6] == stint[i - 1])
        & (stint[i] == stint[i + 2])
        & ~boundary.to_numpy()[i]
    ]
    score = np.where(home, 1.0, -1.0) * (c.points.to_numpy(float) - 1.08)

    def mean(j):
        return (score[j] + score[j + 1] + score[j + 2]) / 3

    lead, pre, post = mean(i - 6), mean(i - 3), mean(i)
    gd = c.game_id.to_numpy()
    q = c.q.to_numpy()
    margin = (
        pd.Series(np.where(home, 1, -1) * c.points.to_numpy())
        .groupby(gd)
        .cumsum()
        .to_numpy()
    )
    # Match stable windows in the same game, quarter and ball side, excluding overlaps.
    groups = (
        pd.DataFrame(dict(game=gd[i], q=q[i], side=home[i]))
        .groupby(["game", "q", "side"])
        .indices
    )
    matched = np.full(len(i), -1)
    for idx in groups.values():
        controls = idx[~change[i[idx]]]
        if not len(controls):
            continue
        for j in idx[change[i[idx]]]:
            opts = controls[np.abs(i[controls] - i[j]) >= 9]
            if len(opts):
                gap = np.abs(margin[i[opts] - 1] - margin[i[j] - 1])
                dist = gap / 6 + np.abs(i[opts] - i[j]) / 30
                if gap[dist.argmin()] <= 12:
                    matched[j] = opts[dist.argmin()]
    frames = []
    for unit, other, sign in [(h, a, 1), (a, h, -1)]:
        before, after = unit[i - 1], unit[i]
        common = before[:, :, None] == after[:, None, :]
        ok = (common.sum((1, 2)) == 4) & (other[i - 1] == other[i]).all(1)
        j = np.flatnonzero(ok)
        m = matched[j]
        incoming = after[j][~common[j].any(1)]
        outgoing = before[j][~common[j].any(2)]
        frames.append(
            pd.DataFrame(
                dict(
                    game_id=gd[i[j]],
                    source_row=c.source_row.to_numpy()[i[j]],
                    incoming=incoming,
                    outgoing=outgoing,
                    matched=m >= 0,
                    control=np.where(m >= 0, c.source_row.to_numpy()[i[m]], -1),
                    effect=np.where(
                        m >= 0, sign * ((post - pre)[j] - (post - pre)[m]), np.nan
                    ),
                    placebo=np.where(
                        m >= 0, sign * ((pre - lead)[j] - (pre - lead)[m]), np.nan
                    ),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def games(c, y):
    chain = pd.read_parquet(
        ROOT / f"var/tracking/chains_full_{y}.parquet",
        columns=[
            "game_id",
            "source_row",
            "actor",
            "origin",
            "ending",
            "fast",
            "early_three",
            "self_created",
            "assisted_three",
        ],
    )
    x = c.merge(chain, on=["game_id", "source_row"], validate="1:1")
    ids = x[LINE].to_numpy(int)
    own = ids[:, :5] == x.actor.to_numpy()[:, None]
    x = x[own.sum(1) == 1].reset_index(drop=True)
    ids = x[LINE].to_numpy(int)
    own = ids[:, :5] == x.actor.to_numpy()[:, None]
    baseline = x.origin.map(
        {"turnover": 1.19, "scoreless": 1.10, "score": 1.06, "other": 1.04}
    ).to_numpy(float)
    state = x.ending.map(
        dict(
            turnover=0,
            foul_line=1.5,
            dunk=1.8,
            layup_or_tip=1.18,
            hook_or_floater=0.98,
            pullup_stepback_or_fade=0.96,
            other_three=1.08,
            other_two=0.82,
        )
    ).to_numpy(float)
    points = x.points.to_numpy(float)
    creation = (state - baseline)[:, None]
    finish = (points - state)[:, None]
    credit = creation * (0.125 + 0.375 * own) + finish * (0.05 + 0.75 * own)
    np.testing.assert_allclose(credit.sum(1), points - baseline, atol=1e-9)
    shot3 = (
        x.ending.eq("other_three") | x.early_three.eq(1) | x.assisted_three.eq(1)
    ).to_numpy()
    inside = x.ending.isin(["dunk", "layup_or_tip"]).to_numpy()

    def broadcast(v):
        return np.broadcast_to(v[:, None], own.shape)

    data = dict(
        value=credit,
        creation=creation * (0.125 + 0.375 * own),
        finish=finish * (0.05 + 0.75 * own),
        own=own,
        peer3=~own & broadcast(shot3),
        peer_inside=~own & broadcast(inside),
        peer_self=~own & broadcast(x.self_created.to_numpy(bool)),
        peer_fast=~own & broadcast(x.fast.to_numpy(bool)),
        team_points=broadcast(points),
        own3=own & broadcast(shot3),
        own_inside=own & broadcast(inside),
        loss=own & broadcast(x.ending.eq("turnover").to_numpy()),
    )

    def group(players, data):
        f = pd.DataFrame({k: v.ravel() for k, v in data.items()})
        gid = pd.factorize(x.game_id)[0]
        z = (
            f.groupby([np.repeat(gid, 5), players.ravel()], sort=False)
            .sum()
            .rename_axis(["idx", "player_id"])
            .reset_index()
        )
        z["game_id"] = x.game_id.drop_duplicates().to_numpy()[z.idx]
        return z.drop(columns="idx")

    off = group(ids[:, :5], dict(**data, on=np.ones_like(own)))
    defense = group(
        ids[:, 5:],
        dict(defense=broadcast((baseline - points) / 5), against=np.ones_like(own)),
    )
    side = x[
        ["game_id", "team", "opponent", "available_at", "trusted"]
    ].drop_duplicates()
    require(len(side) == 2 * c.game_id.nunique(), "game sides")
    styles = (
        x.assign(perimeter=shot3, paint=inside)
        .groupby(["game_id", "team"])[["fast", "perimeter", "paint", "self_created"]]
        .mean()
        .reset_index()
    )
    mapping = pd.DataFrame(
        dict(
            game_id=np.repeat(x.game_id.to_numpy(), 5),
            player_id=ids[:, :5].ravel(),
            team=np.repeat(x.team.to_numpy(), 5),
        )
    ).drop_duplicates()
    out = (
        off.merge(defense, on=["game_id", "player_id"], how="left", validate="1:1")
        .fillna(0)
        .merge(mapping, on=["game_id", "player_id"], validate="1:1")
        .merge(side, on=["game_id", "team"], validate="m:1")
    )
    out = out.merge(
        styles.rename(columns={"team": "opponent"}),
        on=["game_id", "opponent"],
        validate="m:1",
    )
    return out, len(x)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    audit = []
    path = ROOT / "var/court/chains.parquet"
    for y in YEARS:
        c = (
            pd.read_parquet(path, filters=[("season", "=", y)])
            .sort_values(["game_id", "source_row"])
            .reset_index(drop=True)
        )
        ids = c[LINE].fillna(-1).to_numpy(int)
        valid = (ids.min(1) > 0) & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(1)
        c = c[valid].reset_index(drop=True)
        s = swaps(c)
        g, n = games(c, y)
        s = s.merge(
            g[["game_id", "available_at", "trusted"]].drop_duplicates(),
            on="game_id",
            validate="m:1",
        )
        s.to_parquet(OUT / f"swaps_{y}.parquet", index=False)
        g.to_parquet(OUT / f"games_{y}.parquet", index=False)
        audit.append([y, c.game_id.nunique(), len(c), n, len(s), s.matched.sum()])
        print(audit[-1], flush=True)
    pd.DataFrame(
        audit, columns="season games possessions linked isolated matched".split()
    ).to_csv(OUT / "events.csv", index=False)


if __name__ == "__main__":
    main()
