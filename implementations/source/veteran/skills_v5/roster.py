"""Expected rotations and first-25-game minutes for every projected roster member."""

import duckdb
import pandas as pd
import numpy as np
from .model import ALL, load, units
from .data import TEAM, ROOT, V4, BASE, OUT, require, attach
from .matchups import older

PKEY = TEAM + ["player_id", "snapshot"]


def draw(weights, noise, n=5):
    positive = np.asarray(weights) > 0
    require(positive.sum() >= n, "not enough eligible players")
    logits = np.where(positive, np.log(np.maximum(weights, 1e-12)), -np.inf)
    return np.argsort(logits + noise, axis=1)[:, -n:]


def net(m, x, indices):
    result = units(m, x, indices)
    return result[:, :, 0] + result[:, :, 1]


def simulate(r, p):
    pkeys = []
    tkeys = []
    rng = np.random.default_rng(4180)
    r = r.sort_values(PKEY).reset_index(drop=True)
    r["idx"] = attach(r, p, ["player_id"]).ravel()
    for (year, arm), block in r.groupby(["season", "arm"]):
        m, x, meta = load(p, year, arm)
        require(
            pd.Timestamp(meta["through"]) < block.move_date.min(), "future training"
        )
        teams = []
        players = []
        draws = []
        groups = []
        for key, z in block.groupby(TEAM, sort=False):
            before = z.before.to_numpy()
            after = z.after.to_numpy()
            ids = z.idx.to_numpy()
            if (after > 0).sum() < 5:
                continue
            noise = rng.gumbel(size=(64, len(z)))
            if (before > 0).sum() >= 5:
                teams.append(key)
                draws.extend([ids[draw(before, noise)], ids[draw(after, noise)]])
            for j, row in enumerate(z.index):
                if not ids[j]:
                    continue
                w = after.copy()
                w[j] = 0
                chosen = ids[draw(w, noise[:12], 4)]
                players.append(row)
                groups.append(np.column_stack([np.full(len(chosen), ids[j]), chosen]))
        if teams:
            a = np.array(draws)
            v = net(m, x, a.reshape(-1, 5)).reshape(len(teams), 2, 64, -1)
            ok = ((a > 0).sum(2) >= 4).reshape(len(teams), 2, 64)
            support = ok.all(axis=1)
            delta = ((v[:, 1] - v[:, 0]) * support[:, :, None]).sum(1) / np.maximum(
                1, support.sum(1)[:, None]
            )
            f = pd.DataFrame(teams, columns=TEAM)
            f["samples"] = support.sum(1)
            f[ALL] = np.where(support.sum(1)[:, None] >= 32, delta, np.nan)
            tkeys.append(f)
        if players:
            a = np.array(groups)
            values = net(m, x, a.reshape(-1, 5)).reshape(len(a), 12, -1)
            control = a.copy()
            control[:, :, 0] = 0
            base = net(m, x, control.reshape(-1, 5)).reshape(values.shape)
            ok = (a > 0).sum(2) >= 4
            signal = ((values - base) * ok[:, :, None]).sum(1) / np.maximum(
                1, ok.sum(1)[:, None]
            )
            f = r.loc[players, PKEY].copy()
            f[ALL] = np.where(ok.sum(1)[:, None] >= 6, signal, np.nan)
            pkeys.append(f)
    return pd.concat(tkeys, ignore_index=True), pd.concat(pkeys, ignore_index=True)


def observed():
    db = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    db.execute("set threads=2")
    a = db.execute(
        """select game_id,season,game_date,available_at,team_id,player_id,minutes,pts+reb+ast as pra,fga,reason='injury' as injury from player_games where competition='regular_season'"""
    ).df()
    db.close()
    a.available_at = pd.to_datetime(a.available_at, utc=True)
    a.game_date = pd.to_datetime(a.game_date, utc=True)
    g = pd.read_parquet(
        BASE / "var/statrapm/team.parquet",
        columns=["game_id", "team_id", "game_date", "model_tier", "available_at"],
    )
    g.game_date = pd.to_datetime(g.game_date, utc=True)
    a = a.merge(
        g, on=["game_id", "team_id", "game_date", "available_at"], validate="m:1"
    )
    require(a.game_id.nunique() == 14439, "archive linkage")
    a["trusted"] = a.model_tier == "strict"
    a.to_parquet(OUT / "observed.parquet", index=False)
    return a


def rotation(r, p, obs, players):
    package = pd.concat(
        [
            pd.read_parquet(
                V4 / f"cases/net_rating__{panel}.parquet",
                columns=TEAM + ["cutoff", "label_at"],
            )
            for panel in ["full", "strict_subset"]
        ]
    )
    f = r.merge(package, on=TEAM, validate="m:1").merge(
        players, on=PKEY, how="left", validate="1:1"
    )
    f = f[f.before.gt(0) | f.after.gt(0)].copy()
    db = duckdb.connect()
    db.execute("set threads=2")
    a = db.execute("""with times as (select distinct season,arm,team_id,move_date,cutoff,label_at from f),
      games as (select distinct season,team_id,game_date,game_id,available_at from obs),
      dates as (select t.*,g.game_id,g.available_at from times t join games g using(season,team_id)
      where g.game_date>t.move_date and g.available_at>t.cutoff and g.available_at<=t.label_at),
      m as (select d.team_id,d.arm,d.move_date,player_id,sum(coalesce(minutes,0))/25 as actual
      from dates d join obs o using(game_id,team_id) group by all)
      select f.*,coalesce(m.actual,0) actual,j.horizon from f left join m using(team_id,arm,move_date,player_id)
      join (select team_id,arm,move_date,count(*) as horizon from dates group by all) j using(team_id,arm,move_date)""").df()
    db.close()
    require(len(a) == len(f) and a.horizon.eq(25).all(), "rotation horizon")
    idx = attach(a, p, ["player_id"]).ravel()
    for version, t in older(p).items():
        for j, v in enumerate(t[idx].T):
            a[version + str(j)] = v
    a["anchor"] = a.after
    a["weight"] = 1.0
    a["supported"] = a.pair.notna()
    a.to_parquet(OUT / "rotation.parquet", index=False)
    print("rotation", len(a), flush=True)


def main():
    obs = observed()
    p = pd.read_parquet(OUT / "profiles.parquet")
    r = (
        pd.read_parquet(BASE / "veteran/nbafeeds/baseline/rotation.parquet")
        .query("season>=2016")
        .copy()
    )
    r.move_date = pd.to_datetime(r.move_date, utc=True)
    team, player = simulate(r, p)
    team.to_parquet(OUT / "team.parquet", index=False)
    player.to_parquet(OUT / "player.parquet", index=False)
    print(len(team), len(player), flush=True)
    rotation(r, p, obs, player)


if __name__ == "__main__":
    main()
