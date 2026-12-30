"""Possession-level measurement, independent from the acquisition outcomes."""

import numpy as np
import pandas as pd
from scipy import sparse
from veteran.statrapm.fit import LINE, design, normal, estimate
from veteran.skills.profiles import ARMS, YEARS
from veteran.validation.snapshot import ROOT, require, STORE
from veteran.validation.run import check
import json

V1 = (
    ROOT
    / "var/skills/runs/dfd5b0427454626dc2476a8276e00a827fb7a6fb824c6bd8a9a1d968f7173fd1"
)
BASE = (
    STORE
    / "vintages"
    / (json.loads((V1 / "registration.json").read_text())["plan"]["vintage"]
       if (V1 / "registration.json").exists() else "local")
)
OUT = ROOT / "var/skills_v2"
HERE = ROOT / "veteran/skills_v2"


def files(y):
    return [
        ROOT / f"var/tracking/chains_full_{y}.parquet",
        ROOT / f"var/shotvalue/actions_{y}.parquet",
    ]


def events(year, teams):
    chain, actions = files(year)
    c = pd.read_parquet(
        chain,
        columns=[
            "game_id",
            "source_row",
            "action_id",
            "fast",
            "origin",
            "ending",
            "available_at",
            "trusted",
        ],
    )
    a = pd.read_parquet(
        actions,
        columns=[
            "game_id",
            "action_id",
            "source_row",
            "actor",
            "shot",
            "three",
            "rim",
            "made_points",
            "assisted",
            "team",
            "home",
            "distance",
            *LINE,
        ],
    )
    keys = ["game_id", "source_row", "action_id"]
    e = c.merge(a, on=keys, validate="1:1").merge(
        teams, on=["game_id", "home"], validate="m:1"
    )
    require(
        len(c) == len(e)
        and e.team.eq(e.team_id).all()
        and (e.available_at == e.clock).all()
        and not e.duplicated(["game_id", "source_row"]).any(),
        "chain mismatch",
    )
    ids = e[LINE].fillna(-1).to_numpy(int)
    ok = (
        (ids.min(1) > 0)
        & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(1)
        & (ids[:, :5] == e.actor.to_numpy()[:, None]).any(1)
    )
    e = e[ok].sort_values(["available_at", "game_id", "source_row"]).copy()
    for col in ["shot", "three", "rim", "assisted", "fast"]:
        e[col] = e[col].eq(True)
    e["half"] = e.game_id.map({g: i % 2 for i, g in enumerate(e.game_id.unique())})
    # Fixed expected values by first action. No made shot or future-season fit in these weights.
    e["quality"] = np.select(
        [
            e.ending.eq("turnover"),
            e.ending.eq("foul_line"),
            e.three.eq(True),
            e.ending.eq("dunk"),
            e.rim.eq(True),
            e.ending.eq("layup_or_tip"),
        ],
        [0.0, 1.5, 1.08, 1.8, 1.24, 1.02],
        default=0.82,
    )
    e["premium"] = e.shot & (e.three | e.rim)
    return e, len(c)


def games(e):
    ids = e[LINE[:5]].to_numpy()
    own = ids == e.actor.to_numpy()[:, None]

    def flag(x):
        return x.to_numpy()[:, None]

    shot = own & flag(e.shot)
    three = shot & flag(e.three)
    data = dict(
        own=own,
        shots=shot,
        three=three,
        points=shot * flag(e.made_points.fillna(0)),
        catch=three & flag(e.assisted),
        deep=three & flag(e.distance >= 26),
        rim=shot & flag(~e.three & e.rim),
        peer_three=(~own) & flag(e.shot & e.three),
        peer_fast=(~own) & flag(e.fast),
        peer_shot=(~own) & flag(e.shot),
        loss=own & flag(e.ending.eq("turnover")),
    )
    gid = pd.factorize(pd.MultiIndex.from_frame(e[["game_id", "team"]]), sort=False)[0]
    f = pd.DataFrame({k: v.ravel() for k, v in data.items()})
    f["on"] = 1
    g = f.groupby([np.repeat(gid, 5), ids.ravel()], sort=False).sum()
    info = (
        e[["available_at", "game_id", "team", "trusted", "half"]]
        .drop_duplicates(["game_id", "team"])
        .reset_index(drop=True)
    )
    return g.rename_axis(["game", "player_id"]).reset_index().join(info, on="game")


def measure(e, dates):
    e = e.sort_values("available_at", kind="stable")
    ids, ix = np.unique(e[LINE].to_numpy(int), return_inverse=True)
    k = len(ids)
    ix = ix.reshape(-1, 10)
    actor = np.searchsorted(ids, e.actor)
    # Scale team / transition indicators to give them a separate, lighter ridge.
    context = sparse.csr_matrix(
        pd.get_dummies(
            e[["team", "opponent_id", "origin"]].astype(str), dtype=float
        ).values
        * 3
    )
    start = 0
    for cutoff in dates:
        stop = e.available_at.searchsorted(cutoff)
        if not stop:
            continue
        if stop > start:
            s = slice(start, stop)
            base = design(ix[s], k, e.home.iloc[s].to_numpy(float), actor[s])
            x = sparse.hstack(
                [base[:, : 3 * k], context[s], base[:, 3 * k :]], format="csr"
            )
            gram, rhs = normal(
                x, e[["quality", "premium", "shot"]].iloc[s].to_numpy(float)
            )
            if start == 0:
                G, B = gram, rhs
            else:
                G += gram
                B += rhs
            start = stop
        # Penalize context as well as players. Exclude the intercept and home columns.
        beta = estimate(G, B, G.shape[0] - 2, 1)
        n = G.diagonal()
        t = pd.DataFrame(
            dict(
                player_id=ids,
                opportunity=beta[:k, 0],
                redistribution=beta[k : 2 * k, 0],
                premium_suppression=beta[k : 2 * k, 1],
                shot_suppression=beta[k : 2 * k, 2],
                peer_n=n[:k],
                def_n=n[k : 2 * k],
            )
        )
        t.loc[t.peer_n < 100, "opportunity"] = np.nan
        t.loc[
            t.def_n < 100, ["redistribution", "premium_suppression", "shot_suppression"]
        ] = np.nan
        t["latest"] = e.available_at.iloc[stop - 1]
        t["snapshot"] = cutoff
        yield t[(t.peer_n + t.def_n) > 0]


def main():
    check(V1)
    teams = pd.read_parquet(
        BASE / "var/statrapm/team.parquet",
        columns=["game_id", "home", "team_id", "opponent_id", "available_at"],
    ).rename(columns={"available_at": "clock"})
    dates = pd.read_parquet(
        V1 / "profiles.parquet", columns=["season", "snapshot"]
    ).drop_duplicates()
    audits = []
    previous = None
    results = []
    for y in YEARS:
        e, total = events(y, teams)
        games(e).to_parquet(OUT / f"game_{y}.parquet", index=False)
        pool = (
            pd.concat([previous, e], ignore_index=True) if previous is not None else e
        )
        ds = sorted(dates[dates.season == y].snapshot.unique())
        for arm in ARMS:
            one = e if arm == "full" else e[e.trusted]
            window = pool if arm == "full" else pool[pool.trusted]
            audits.append(
                [
                    y,
                    arm,
                    total if arm == "full" else None,
                    len(one),
                    one.game_id.nunique(),
                ]
            )
            for h in [-1, 0, 1]:
                source = window if h == -1 else one[one.half == h]
                for t in measure(source, ds if h == -1 else ds[-1:]):
                    results.append(t.assign(season=y, arm=arm, half=h))
        previous = e
        print(y, len(e), flush=True)
    pd.concat(results, ignore_index=True).to_parquet(
        OUT / "effects.parquet", index=False
    )
    pd.DataFrame(
        audits, columns=["season", "arm", "raw_full", "valid", "games"]
    ).to_csv(OUT / "audit.csv", index=False)


if __name__ == "__main__":
    main()
