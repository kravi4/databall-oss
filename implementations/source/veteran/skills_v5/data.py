"""Historical identities and skills at pre-game cutoffs."""

from veteran.skills.benchmark import TEAM as TEAM

import numpy as np
import pandas as pd
from veteran.skills_v2.build import V1, BASE as BASE
from veteran.skills_v3.events import V2, ROOT, YEARS, LINE, require
from veteran.skills_v4.state import V3, DIM
from veteran.skills_v4.benchmark import B as V4
from veteran.skills.benchmark import KEY

OUT = ROOT / "var/skills_v5"
HERE = ROOT / "veteran/skills_v5"
ARMS = ["full", "strict"]
OLD = {
    "V1": ["opportunity", "redistribution", "gravity", "portability", "elasticity"],
    "V2": [
        "opportunity",
        "redistribution",
        "gravity",
        "portability",
        "elasticity",
        "speed_beta",
        "spacing_beta",
    ],
    "V3": [
        "mean_fit",
        "attribution",
        "latent",
        "substitution",
        "coef_three",
        "coef_tempo",
    ],
    "V4": ["filtered", "emb_pca", "emb_supervised", "dynamic_rapm", "decayed"],
}
SKILLS = DIM + ["emb_pca", "decayed", "age_prior", "uncertainty", "injury"]


def profiles():
    p = pd.read_parquet(V4 / "profiles.parquet")
    require(
        (p.latest < p.snapshot).all() and (p.lineup_latest < p.snapshot).all(),
        "late state",
    )
    p = p[KEY + list(dict.fromkeys(SKILLS + OLD["V4"]))].copy()
    for name, base in [("V1", V1), ("V2", V2), ("V3", V3)]:
        f = pd.read_parquet(base / "profiles.parquet")
        f = f[f.half == -1]
        require((f.latest < f.snapshot).all(), "profile timing")
        p = p.merge(
            f[KEY + OLD[name]].rename(columns={k: name + k for k in OLD[name]}),
            on=KEY,
            how="left",
            validate="1:1",
        )
    r = pd.read_parquet(ROOT / "var/veteran/expansion/snapshots.parquet")
    r.snapshot = pd.to_datetime(r.snapshot, utc=True)
    require((r.latest < r.snapshot).all(), "rapm timing")
    p = p.merge(
        r[KEY + ["off", "defense"]].rename(columns={"defense": "stop"}),
        on=KEY,
        how="left",
        validate="1:1",
    )
    p["rapm"] = (p.off + p.stop).fillna(p.decayed)
    for m in ["off", "stop"]:
        p[m] = p[m].fillna(p.decayed / 2)
    p.to_parquet(OUT / "profiles.parquet", index=False)
    return p


def attach(g, p, players):
    ids = g[players].to_numpy(int)
    lookup = pd.MultiIndex.from_frame(p[KEY])
    ix = pd.MultiIndex.from_arrays(
        [np.repeat(g[k].to_numpy(), len(players)) for k in KEY[:-1]] + [ids.ravel()]
    )
    return (lookup.get_indexer(ix) + 1).reshape(ids.shape)


def cutoffs(g, p):
    dates = pd.DatetimeIndex(sorted(p.snapshot.unique()))
    j = dates.searchsorted(g.cutoff, side="right") - 1
    g["snapshot"] = dates[j].where(j >= 0)
    return g


def style(y):
    z = pd.read_parquet(ROOT / f"var/skills_v3/games_{y}.parquet")
    t = z.groupby(
        ["game_id", "team", "opponent", "available_at", "trusted"], as_index=False
    )[["own3", "own_inside", "own", "loss"]].sum()
    return t


def unfamiliar(z, arm):
    g = z if arm == "full" else z[z.trusted]
    g = g.sort_values(["available_at", "game_id"]).copy()
    # Opponent defense as measured by the preceding 20 teams' opening outcomes.
    a = g.groupby("opponent")[["own3", "own_inside", "loss", "own"]].transform(
        lambda x: x.shift().rolling(20, min_periods=15).sum()
    )
    d = a[["own3", "own_inside", "loss"]].div(a.own, axis=0)
    mean = d.groupby(g.team).transform(
        lambda x: x.shift().rolling(20, min_periods=15).mean()
    )
    dist = (((d - mean) / [0.045, 0.035, 0.022]) ** 2).sum(axis=1, min_count=3) ** 0.5
    g["distance"] = dist
    g["novel"] = dist >= 1.5
    return g[["game_id", "team", "distance", "novel"]]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    p = profiles()
    z = pd.concat([style(y) for y in YEARS], ignore_index=True)
    styles = {arm: unfamiliar(z, arm) for arm in ARMS}
    seen = set()
    audit = []
    for year in YEARS:
        c = pd.read_parquet(
            ROOT / "var/court/chains.parquet", filters=[("season", "=", year)]
        ).sort_values(["available_at", "game_id", "source_row"])
        ids = c[LINE].fillna(-1).to_numpy(int)
        valid = (ids.min(1) > 0) & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(1)
        c = c[valid].copy()
        c[LINE] = np.column_stack(
            [np.sort(ids[valid, :5], 1), np.sort(ids[valid, 5:], 1)]
        )
        keys = [
            "season",
            "game_id",
            "team",
            "opponent",
            "available_at",
            "home",
            "trusted",
        ] + LINE
        g = c.groupby(keys, sort=False).points.agg(["sum", "size"]).reset_index()
        g["actual"] = 100 * g["sum"] / g["size"]
        g["cutoff"] = g.available_at.dt.floor("D") - pd.Timedelta(days=1)
        five = pd.MultiIndex.from_frame(g[LINE[:5]])
        first = {}
        flags = []
        for key, game in zip(five, g.game_id):
            flags.append(key not in seen and first.setdefault(key, game) == game)
        seen.update(first)
        g["unseen"] = flags
        for arm in ARMS:
            a = g if arm == "full" else g[g.trusted]
            a = a.merge(
                styles[arm], on=["game_id", "team"], how="left", validate="m:1"
            ).assign(arm=arm)
            a = cutoffs(a, p[p.season == year])
            ix = attach(a, p, LINE)
            a["known"] = (ix > 0).sum(1)
            a[["i" + str(k) for k in range(10)]] = ix
            a.to_parquet(OUT / f"match_{year}_{arm}.parquet", index=False)
            audit.append(
                [
                    year,
                    arm,
                    a.game_id.nunique(),
                    len(a),
                    a["size"].sum(),
                    a.loc[a.unseen, "size"].sum(),
                    a.loc[a.novel.eq(True), "size"].sum(),
                    (a.known == 10).sum(),
                ]
            )
        print(year, len(g), flush=True)
    pd.DataFrame(
        audit,
        columns="season arm games matchups possessions unseen novel complete".split(),
    ).to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
