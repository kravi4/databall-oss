"""Retrospective player seasons and official schedule labels. Never use current RAPM in forecasts."""

from pathlib import Path
import duckdb
import pandas as pd
from threadpoolctl import threadpool_limits
from warehouse.build import DB
from ..market.build import RESULTS, S
from ..market.build import read as read
from ..impact import read as cached, rapm

CACHE = Path("var/returns")


def load(key):
    return pd.read_parquet(CACHE / f"{key}.parquet")


def save(df, key):
    df.to_parquet(CACHE / f"{key}.parquet", index=False)


@threadpool_limits.wrap(limits=1)
def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set timezone='UTC';set threads=3")
        db.execute(
            (Path(__file__).parents[1] / "features.sql")
            .read_text()
            .split("create temp table legs")[0]
        )
        games = db.sql(
            """select season,game_id,game_date,available_at,team_id,win::int w,pts,allowed,counted_possessions poss,def_pos,model_tier='strict' trusted from tg order by game_date,game_id"""
        ).df()
        save(games, "games")
        save(
            db.sql(
                """select season,team_id,min(game_date) first_playoff from team_games where competition='playoffs' group by all"""
            ).df(),
            "post",
        )
        save(
            db.sql(
                """select g.season,g.team_id,g.game_date,g.game_id,g.model_tier='strict' trusted,p.player_id,p.minutes from tg g join player_games p using(team_id,game_id) where p.minutes>0"""
            ).df(),
            "minutes",
        )
        save(
            db.sql(
                """select season,player_id,min(salary) as usd from salaries where salary>0 and player_id is not null group by all having count(distinct salary)=1"""
            ).df(),
            "pay",
        )
        save(
            db.sql(
                """select season,overall_pick slot,person_id player_id,player_name,team_id selector from 'datasets/specialty/draft/draft_*.parquet' where season between 2015 and 2026"""
            ).df(),
            "draft",
        )
    frames = []
    box = load("minutes")
    for y, g in cached("matchups").groupby("season"):
        for arm in ["full", "strict"]:
            h = g if arm == "full" else g[g.trusted]
            z = rapm(h).reset_index()
            z["season"] = y
            z["arm"] = arm
            z["last_at"] = h.available_at.max()
            minutes = (
                box[(box.season == y) & ((arm == "full") | box.trusted)]
                .groupby("player_id")
                .minutes.sum()
            )
            z["minutes"] = z.player_id.map(minutes).fillna(0)
            frames.append(z)
        print(y, flush=True)
    r = pd.concat(frames, ignore_index=True).merge(
        load("pay"), on=["season", "player_id"], how="left", validate="many_to_one"
    )
    r["cap"] = r.season.map({y: s["cap"] for y, s in S.items()})
    r.to_csv(RESULTS / "returns_impact.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
