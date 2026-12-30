import numpy as np
import pandas as pd
from .base import V6, V7, V5, KEY, M, ALL, TEAM, L, ARMS, read, save, B
from veteran.skills_v6.features import values

E = ["zlive", "zthree", "zrim", "zsetup", "zquick"]


def prepare():
    f = read("states")
    for name, col in zip(
        M[:5] + ["logit3"], ["points", "rim", "three", "giveaway", "setup", "logit"]
    ):
        f[name] = (f["a_" + col] + f["b_" + col]) * (-1 if name == "security" else 1)
    f["scale"] = f.se_points
    p = pd.read_parquet(V7 / "profiles.parquet")
    f = f.merge(p[KEY + ["load", "absence", "volume", "pplay"]], on=KEY, validate="1:1")
    _, c = values()
    origins = []
    for y in range(2016, 2027):
        g = pd.read_parquet(
            V6.parent / f"pos_{y - 1}.parquet",
            columns=["team", "available_at", "trusted", *L[:5]],
        )
        g = g[g.available_at < pd.Timestamp(f"{y - 1}-06-01", tz="UTC")]
        for arm in ARMS:
            h = g if arm == "full" else g[g.trusted]
            a = (
                h.melt(
                    id_vars=["team", "available_at"],
                    value_vars=L[:5],
                    value_name="player_id",
                )
                .sort_values("available_at")
                .drop_duplicates("player_id", keep="last")
            )
            origins.append(a[["team", "player_id"]].assign(arm=arm, season=y))
    f = f.merge(pd.concat(origins), on=KEY, how="left", validate="1:1")
    allteams = []
    for (arm, y), u in f.groupby(["arm", "season"]):
        t = c[(c.arm == arm) & (c.season == y)].set_index("team_id")
        assert max(u.latest8.max(), t.through.max()) < pd.Timestamp(
            f"{y - 1}-06-01", tz="UTC"
        )
        e = t[E].to_numpy()
        inv = np.linalg.inv(np.cov(e.T) + 0.25 * np.eye(5))
        home = t[E].reindex(u.team).to_numpy()
        # Fixed small interaction basis, scale in rate points per 100
        coeff = u[
            ["security", "pressure", "spacing", "pressure", "creation"]
        ].to_numpy() / np.sqrt(5)
        pred = coeff @ e.T
        variance = pred.var(axis=1)
        for j, team in enumerate(t.index):
            d = e[j] - home
            v = u[KEY + M].copy()
            v["team_id"] = team
            v["distance8"] = np.sqrt(((d @ inv) * d).sum(1))
            v["match8"] = (coeff * d).sum(1)
            v["stability8"] = 1 / (1 + variance)
            v["role8"] = u.volume.to_numpy() * e[j, 3] / 10
            allteams.append(v)
    save(pd.concat(allteams), "environment")
    save(f, "player")
    # Paired successive one-year estimates include accumulated prior dependence.
    a = f.merge(f.assign(season=f.season + 1), on=KEY, suffixes=("", "_lag"))
    log = []
    for (arm, z), g in a.groupby(
        ["arm", pd.cut(a.exposure8_lag, [0, 1000, 4000, 10000, np.inf], labels=False)]
    ):
        for col in M:
            log.append([arm, z, col, len(g), g[col].corr(g[col + "_lag"])])
    pd.DataFrame(log, columns=["arm", "bin", "metric", "n", "correlation"]).to_csv(
        B / "stability.csv", index=False
    )


def roster():
    r = pd.read_parquet(V7 / "minutes.parquet")
    r["d"] = r.allocated * np.where(r.side == "after", 1, -1) / 48
    r = r.merge(read("environment"), on=KEY + ["team_id"], how="left", validate="m:1")
    r[ALL] = r[ALL].fillna(0).mul(r.d, axis=0)
    save(r.groupby(TEAM)[ALL].sum().reset_index(), "team")


def lineup(arm):
    u = read("environment").query("arm==@arm")
    g = pd.read_parquet(
        V5.parent / f"games_{arm}.parquet",
        columns=["season", "team", "game_id", "unseen", "novel", "weight", *L],
    )
    blocks = []
    for y, z in g[g.season >= 2018].groupby("season"):
        b = u[u.season == y].set_index(["team_id", "player_id"])[ALL]
        a = np.zeros((len(z), len(ALL)))
        for i, k in enumerate(L):
            a += (1 if i < 5 else -1) * b.reindex(
                pd.MultiIndex.from_arrays([z.team, z[k]])
            ).fillna(0).to_numpy()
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
