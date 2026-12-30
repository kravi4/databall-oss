"""Point-in-time vector projections. One row per forecast case."""

import numpy as np
import pandas as pd
from .base import ROOT, ARMS, TEAM, L, save, frame, require
from .tactics import K

T = ["t_" + k for k in K]
G = ["g_origin", "g_rim_space", "g_setup_cut", "g_speed", "g_sensitivity"]
H = ["h_precision", "h_support", "h_se"]
ALL = T + G + H
KEY = ["season", "arm", "player_id"]
CTX = ["season", "arm", "team_id"]


def values():
    p = frame("skills")
    c = frame("contexts")
    for col in ["live", "three", "rim", "setup", "quick"]:
        c["z" + col] = c.groupby(["season", "arm"])[col].transform(
            lambda x: (x - x.mean()) / x.std()
        )
    return p, c


def enrich(g, p, c):
    z = g.merge(p, on=KEY, how="left", validate="m:1").merge(
        c[CTX + [k for k in c if k.startswith("z")]], on=CTX, how="left", validate="m:1"
    )
    if "cutoff" in z:
        require((z.through.isna() | (z.through < z.cutoff)).all(), "future skill")
    for k in K:
        z["t_" + k] = z["o" + k] + z["d" + k]
    z["g_origin"] = z.zlive * (z.oorigin + z.dorigin)
    z["g_rim_space"] = z.zthree * z.orim + z.zrim * z.othree
    z["g_setup_cut"] = z.zsetup * z.orim
    z["g_speed"] = z.zquick * z.oquick
    z["g_sensitivity"] = abs(z.oorigin + z.dorigin)
    z["h_precision"] = z.t_points * z.reliability
    z["h_support"] = np.log1p(z.exposure)
    z["h_se"] = z.se100
    return z


def match(p, c, arm):
    g = pd.read_parquet(
        ROOT / f"var/skills_v5/games_{arm}.parquet",
        columns=["game_id", "team", "season", "weight", "unseen", "novel", *L],
    )
    g = g[g.season >= 2018].reset_index(drop=True)
    blocks = []
    for y, z in g.groupby("season"):
        z = z.copy()
        s = p[(p.arm == arm) & (p.season == y)].set_index("player_id")
        v = c[(c.arm == arm) & (c.season == y)].set_index("team_id").reindex(z.team)

        def unit(side, ids):
            cols = [side + k for k in K + ["origin"]] + [
                "reliability",
                "exposure",
                "se100",
            ]
            return (
                s[cols]
                .reindex(z[ids].to_numpy().ravel())
                .fillna(0)
                .to_numpy()
                .reshape(len(z), 5, -1)
            )

        o = unit("o", L[:5])
        d = unit("d", L[5:])
        diff = (o - d).sum(1)
        z[T] = diff[:, : len(T)]
        z[G] = np.column_stack(
            [
                diff[:, 8] * v.zlive,
                (
                    o[:, :, 1].sum(1) * o[:, :, 2].sum(1)
                    - (o[:, :, 1] * o[:, :, 2]).sum(1)
                )
                / 20,
                diff[:, 1] * v.zsetup,
                diff[:, 5] * v.zquick,
                np.abs(diff[:, 8]),
            ]
        )
        z[H] = np.column_stack(
            [
                (o[:, :, 0] * o[:, :, 9] - d[:, :, 0] * d[:, :, 9]).sum(1),
                np.log1p(np.concatenate([o, d], 1)[:, :, 10]).mean(1),
                np.concatenate([o, d], 1)[:, :, 11].mean(1),
            ]
        )
        blocks.append(z)
    g = pd.concat(blocks)
    for task, mask in [("unseen", g.unseen), ("opponent", g.novel.eq(True))]:
        f = g[mask].copy()
        keys = ["game_id", "team"] + (L[:5] if task == "unseen" else [])
        f[ALL] = f[ALL].mul(f.weight, axis=0)
        agg = f.groupby(keys)[ALL + ["weight"]].sum()
        save(agg[ALL].div(agg.weight, axis=0).reset_index(), task + "_" + arm)


def water(w):
    w = np.array(w, float)
    require((w > 0).sum() >= 5, "short roster")
    out = np.zeros_like(w)
    for i in range(len(w)):
        if w.sum() <= 0:
            break
        trial = w * (240 - out.sum()) / w.sum()
        active = trial > 48
        if not active.any():
            out += trial
            break
        out[active] = 48
        w[active] = 0
    require(abs(out.sum() - 240) < 1e-6 and out.max() <= 48.000001, "minutes")
    return out


def five(weights, u):
    return np.searchsorted(np.cumsum(weights) / 48, np.arange(5) + u, side="right")


def roster(p, c):
    r = (
        pd.read_parquet(ROOT / "veteran/nbafeeds/baseline/rotation.parquet")
        .query("season>=2018")
        .copy()
    )
    r.move_date = pd.to_datetime(r.move_date, utc=True)
    r = enrich(r, p, c)
    rows = []
    units = []
    rng = np.random.default_rng(619)
    for key, g in r.groupby(TEAM):
        if min((g.before > 0).sum(), (g.after > 0).sum()) < 5:
            continue
        a = water(g.before)
        b = water(g.after)
        d = (b - a) / 48
        feats = d @ g[ALL].fillna(0).to_numpy()
        rows.append(
            [
                *key,
                *feats,
                np.abs(d[g.exposure.notna()]).sum() / max(np.abs(d).sum(), 1e-8),
            ]
        )
        order = rng.permutation(len(g))
        ids = g.player_id.to_numpy()[order]
        for side, w in [("before", a), ("after", b)]:
            for j, u in enumerate((np.arange(32) + 0.5) / 32):
                lineup = ids[five(w[order], u)]
                require(len(set(lineup)) == 5, "duplicate")
                units.append([*key, side, j, *lineup])
    save(pd.DataFrame(rows, columns=TEAM + ALL + ["coverage"]), "teams")
    save(pd.DataFrame(units, columns=TEAM + ["side", "draw"] + L[:5]), "lineups")
    save(r, "rotation")


def run():
    p, c = values()
    roster(p, c)
    for arm in ARMS:
        match(p, c, arm)


if __name__ == "__main__":
    run()
