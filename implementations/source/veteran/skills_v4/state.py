"""Causal game-by-game filter with diagonal observation and transition noise."""

import duckdb
import numpy as np
import pandas as pd
from veteran.skills_v3.events import OUT as PRIOR, YEARS, ROOT, require

HERE = ROOT / "veteran/skills_v4"
OUT = ROOT / "var/skills_v4"
V3 = PRIOR / "bench"
BOX = "score passing boards steals blocks losses longrange".split()
CREDIT = ["creation", "finish", "defense", "inside"]
DIM = BOX + CREDIT
TRACK = ["drives", "catch_shoot", "pullups", "rim_defense", "passes", "post_touches"]
CENTER = np.array([21, 4.5, 9, 1.5, 1, 2.5, 6, 0, 0, 0, 5])
SPREAD = np.array([8, 3, 4, 0.7, 1, 1.3, 5, 2, 3, 2, 4])
OBS = np.array([65, 100, 75, 240, 180, 220, 55, 500, 420, 850, 70])


def predict(mu, var, days, age, hurt):
    dt = days[:, None]
    phi = np.exp(-dt / 1080)
    trend = np.clip((26 - age) / 7, -1, 1)[:, None] * np.array(
        [0.12, 0.04, 0.04, 0.06, 0.06, 0, 0.01, 0.05, 0.05, 0.08, 0.12]
    )
    effect = np.array([0.05, 0, 0.02, 0.03, 0.03, 0, 0, 0.02, 0.02, 0.05, 0.05])
    m = phi * mu + trend * dt / 365 - hurt[:, None] * effect
    v = phi**2 * var + (1 - phi**2) + 0.06 * hurt[:, None]
    return m, v


def update(mu, var, y, exposure):
    precision = exposure[:, None] / OBS
    post = 1 / (1 / var + precision)
    return mu + post * precision * (y - mu), post


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    d = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    d.execute("set threads=2")
    bio = (
        d.execute(
            """select PLAYER_ID as player_id,end_year,try_strptime(BIRTH_DATE,'%b %d, %Y') born from season_rosters"""
        )
        .df()
        .dropna()
    )
    raw = d.execute("""select season,game_id,team_id as team,player_id,available_at,minutes,pts,ast,reb,stl,blk,tov,fg3a,
    coalesce(reason in ('injury','concussion_protocol'),false) hurt from player_games where competition='regular_season' and (minutes>0 or reason in ('injury','concussion_protocol'))""").df()
    d.close()
    raw.available_at = pd.to_datetime(raw.available_at, utc=True)
    g = pd.concat(
        [
            pd.read_parquet(
                PRIOR / f"games_{y}.parquet",
                columns=[
                    "game_id",
                    "team",
                    "player_id",
                    "available_at",
                    "trusted",
                    "on",
                    "creation",
                    "finish",
                    "defense",
                    "own_inside",
                ],
            )
            for y in YEARS
        ]
    )
    keys = ["game_id", "team", "player_id", "available_at"]
    info = g[["game_id", "available_at", "trusted"]].drop_duplicates()
    a = raw.merge(info, on=["game_id", "available_at"], validate="m:1").merge(
        g.drop(columns="trusted"), on=keys, how="left", validate="1:1"
    )
    require(len(a) > 0.97 * len(raw), "insufficient game linkage")
    a = a.sort_values(["available_at", "game_id", "player_id"])
    a.to_parquet(OUT / "observations.parquet", index=False)
    bio.to_parquet(OUT / "birth.parquet", index=False)
    print(len(raw), len(a), a.hurt.sum(), flush=True)
    return a, bio


def run(raw, bio, arm, dates):
    g = raw if arm == "full" else raw[raw.trusted]
    g = g.reset_index(drop=True)
    ids, idx = np.unique(g.player_id.to_numpy(), return_inverse=True)
    idx = idx.ravel()
    k = len(ids)
    mu = np.zeros((k, len(DIM)))
    var = np.ones_like(mu)
    n = np.zeros(k)
    hurt = np.zeros(k)
    last = np.full(k, np.nan)
    latest = np.full(k, np.nan)
    stamps = g.available_at.to_numpy(dtype="datetime64[ns]")
    days = stamps.astype("datetime64[D]").astype(float)
    w = g.on.fillna(0).to_numpy(float)
    data = (
        g[
            [
                "pts",
                "ast",
                "reb",
                "stl",
                "blk",
                "tov",
                "fg3a",
                "creation",
                "finish",
                "defense",
                "own_inside",
            ]
        ]
        .fillna(0)
        .to_numpy(float)
    )
    y = ((100 * data / np.maximum(1, w[:, None]) - CENTER) / SPREAD).clip(-12, 12)
    injuries = g.hurt.to_numpy(float)
    groups = list(g.groupby("game_id", sort=False).indices.values())
    pointer = 0
    rows = []
    for stamp in dates:
        today = stamp.timestamp() / 86400
        born = (
            bio[bio.end_year < stamp.year - (stamp.month < 10)]
            .groupby("player_id")
            .born.agg(["min", "max"])
            .reindex(ids)
        )
        birthday = (
            born["min"]
            .where(born["min"] == born["max"])
            .to_numpy(dtype="datetime64[D]")
            .astype(float)
        )
        birthday[birthday < -50000] = np.nan
        while (
            pointer < len(groups) and stamps[groups[pointer][0]] < stamp.to_datetime64()
        ):
            q = groups[pointer]
            pointer += 1
            i = idx[q]
            require(len(set(i)) == len(i), "duplicate game player")
            day = days[q[0]]
            gap = np.nan_to_num(day - last[i])
            age = np.nan_to_num((day - birthday[i]) / 365.25, nan=26.0)
            m, v = predict(mu[i], var[i], gap, age, injuries[q])
            mu[i], var[i] = update(m, v, y[q], w[q])
            n[i] = n[i] * np.exp(-gap / 540) + w[q]
            hurt[i] = hurt[i] * np.exp(-gap / 45) + injuries[q]
            last[i] = day
            latest[i] = stamps[q[0]].astype("int64")
        take = np.flatnonzero((n > 0) & (today - last < 760))
        age = (today - birthday[take]) / 365.25
        lag = today - last[take]
        m, v = predict(
            mu[take], var[take], lag, np.nan_to_num(age, nan=26.0), np.zeros(len(take))
        )
        out = pd.DataFrame(m, columns=DIM)
        out["age"] = age
        out["uncertainty"] = np.sqrt(v.mean(1))
        out["impact_sd"] = np.sqrt((v[:, 7:10] * SPREAD[7:10] ** 2).sum(1))
        out["exposure"] = n[take] * np.exp(-lag / 540)
        out["injury"] = hurt[take] * np.exp(-lag / 45)
        out["latest"] = pd.to_datetime(latest[take].astype("int64"), utc=True)
        out["player_id"] = ids[take]
        out["arm"] = arm
        out["snapshot"] = stamp
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def main():
    raw, bio = prepare()
    schedules = pd.read_parquet(
        V3 / "profiles.parquet", columns=["season", "snapshot"]
    ).drop_duplicates()
    starts = raw.groupby("season").available_at.min().dt.floor("D")
    ends = raw.groupby("season").available_at.max()
    calendar = pd.DataFrame({"start": starts, "end": ends})
    calendar.to_csv(OUT / "calendar.csv")
    dates = sorted(set(schedules.snapshot) | set(starts))
    z = pd.concat(
        [run(raw, bio, arm, dates) for arm in ["full", "strict"]], ignore_index=True
    )
    require(z.latest.lt(z.snapshot).all(), "late state")
    track = pd.read_parquet(ROOT / "var/veteran/inputs/lagged.parquet")
    z["end_year"] = z.snapshot.map(
        {
            t: max([y for y in YEARS if ends[y] + pd.Timedelta(days=40) < t], default=0)
            for t in dates
        }
    )
    z = z.merge(track, on=["end_year", "player_id"], how="left", validate="m:1")
    z.to_parquet(OUT / "states.parquet", index=False)
    print(len(z), z.age.notna().mean())


if __name__ == "__main__":
    main()
