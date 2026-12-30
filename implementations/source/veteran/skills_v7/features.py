import numpy as np
import pandas as pd
from .base import ROOT, TEAM, V6, frame, save, L, ARMS, require
from veteran.skills_v6.features import water

J = ["j_score", "j_rim", "j_shoot", "j_turn", "j_setup", "j_shock", "j_sd"]
K = ["k_time", "k_vol", "k_trend", "k_play", "k_load", "k_usage", "k_hurt"]
ALL = J + K
KEY = ["arm", "season", "player_id"]


def profiles():
    p = frame("profiles")
    for name, col in zip(J[:5], ["points", "rim", "three", "giveaway", "setup"]):
        p[name] = p["o" + col] + p["d" + col]
    p[J[5:] + K] = p[
        [
            "innovation",
            "se",
            "load",
            "vol",
            "trend",
            "pplay",
            "rate",
            "volume",
            "absence",
        ]
    ].to_numpy(dtype=float)
    return p[KEY + ALL + ["state_clock"]]


def rosters(p):
    r = pd.read_parquet(V6 / "rotation.parquet")[
        TEAM + ["player_id", "before", "after"]
    ].merge(p, on=KEY, how="left", validate="m:1")
    require(
        (r.state_clock.isna() | (r.state_clock < r.move_date)).all(), "roster clock"
    )
    rows = []
    members = []
    for key, g in r.groupby(TEAM):
        if min((g.before > 0).sum(), (g.after > 0).sum()) < 5:
            continue
        delta = []
        for side in ["before", "after"]:
            m = g[side].to_numpy()
            # Blend prior player opportunity with team forecast before imposing capacity.
            w = np.where(m > 0, 0.75 * m + 0.25 * g.k_time.fillna(g[side]), 0)
            allocated = water(w)
            delta.append(allocated)
            for player, v, u in zip(g.player_id, m, allocated):
                members.append([*key, player, side, v, u])
        d = (delta[1] - delta[0]) / 48
        rows.append([*key, *(d @ g[ALL].fillna(0).to_numpy())])
    save(pd.DataFrame(rows, columns=TEAM + ALL), "teams")
    save(
        pd.DataFrame(
            members, columns=TEAM + ["player_id", "side", "projected", "allocated"]
        ),
        "minutes",
    )


def match(arm):
    s = frame("profiles").query("arm==@arm")
    u = profiles().query("arm==@arm")
    g = pd.read_parquet(
        ROOT / f"var/skills_v5/games_{arm}.parquet",
        columns=["season", "team", "game_id", "unseen", "novel", "weight", *L],
    )
    blocks = []
    for y, z in g[g.season >= 2018].groupby("season"):
        t = s[s.season == y].set_index("player_id")
        require(
            t.state_clock.max() < pd.Timestamp(f"{y - 1}-06-01", tz="UTC"), "history"
        )
        b = u[u.season == y].set_index("player_id")
        values = []
        for letter, ids in [("o", L[:5]), ("d", L[5:])]:
            arr = pd.concat(
                [
                    t[
                        [
                            letter + k
                            for k in ["points", "rim", "three", "giveaway", "setup"]
                        ]
                    ],
                    b[J[5:] + K],
                ],
                axis=1,
            )
            values.append(
                arr.reindex(z[ids].to_numpy().ravel())
                .fillna(0)
                .to_numpy()
                .reshape(len(z), 5, -1)
                .sum(1)
            )
        z = z.copy()
        z[ALL] = values[0] - values[1]
        blocks.append(z)
    a = pd.concat(blocks)
    for target, mask in [("unseen", a.unseen), ("opponent", a.novel.eq(True))]:
        keys = ["game_id", "team"] + (L[:5] if target == "unseen" else [])
        f = a[mask].copy()
        f[ALL] = f[ALL].mul(f.weight, axis=0)
        t = f.groupby(keys)[ALL + ["weight"]].sum()
        save(t[ALL].div(t.weight, axis=0).reset_index(), target + "_" + arm)


def run():
    rosters(profiles())
    for arm in ARMS:
        match(arm)


if __name__ == "__main__":
    run()
