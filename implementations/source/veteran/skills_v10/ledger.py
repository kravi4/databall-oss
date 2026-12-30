"""Recompute score gaps and measure event classes without attributing unidentified awards."""

import duckdb
import pandas as pd
from .base import ROOT, V6, save, csv


def run():
    db = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    db.execute("set threads=3;set timezone='UTC'")
    official = pd.read_parquet(V6 / "official.parquet")
    db.register("official", official)
    events = db.execute("""select e.season,action_type,sub_type,count(*) n,sum(e.pts) points from events e semi join official using(game_id)
 group by all order by 1,2,3""").df()
    csv(events, "event_types")
    rows = []
    for t in [
        "games",
        "events",
        "event_lineups",
        "possessions",
        "lineups",
        "rotations",
        "player_games",
        "injury_events",
        "reports",
        "coaches",
        "movements",
        "roster_intervals",
        "salaries",
        "contracts",
        "league_caps",
        "game_release",
        "score_reconciliation",
        "point_adjustments",
    ]:
        c = db.execute("describe " + t).df().column_name.tolist()
        sql = (
            "select season,count(*) n from " + t + " group by season"
            if "season" in c
            else "select null as season,count(*) n from " + t
        )
        z = db.execute(sql).df()
        z["dataset"] = t
        z["fields"] = ",".join(c)
        rows.append(z)
    csv(pd.concat(rows), "inventory")
    csv(
        db.execute("select path,sha256,records,format,pinned from inventory").df(),
        "catalog",
    )
    db.execute(
        f"create temp view cycles as select * from read_parquet('{V6.parent}/pos_*.parquet')"
    )
    a = db.execute("""with p as (select game_id,team as team_id,count(*) n,sum(points) raw, bool_and(trusted) trusted from cycles group by all),
 b as (select game_id,team_id,basis,sum(points) credited from point_adjustments group by all),
 c as (select game_id,team_id,sum(credited) as additions from b group by all)
 select o.*,n,raw,trusted,coalesce(additions,0) as awards,pts-raw as gap,pts-raw-coalesce(additions,0) remainder
 from official o left join p using(game_id,team_id) left join c using(game_id,team_id)""").df()
    assert len(a) == 28878 and a.raw.notna().all()
    save(a, "ledger")
    q = (
        a.groupby(["season", "reconciliation"])
        .agg(
            sides=("team_id", "size"),
            possessions=("n", "sum"),
            raw_error=("gap", lambda v: v.abs().sum()),
            unexplained=("remainder", lambda v: v.abs().sum()),
            official_error=(
                "official_adjusted",
                lambda x: abs(x - a.loc[x.index, "pts"]).sum(),
            ),
        )
        .reset_index()
    )
    csv(q, "accounting")
    print(q.groupby("reconciliation").sum())
    signals = pd.read_csv(ROOT / "veteran/intelligence/signals.csv")
    csv(signals.groupby("signal").size().reset_index(name="n"), "reports")
    db.close()


if __name__ == "__main__":
    run()
