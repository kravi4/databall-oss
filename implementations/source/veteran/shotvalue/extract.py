"""Match scoring actions to the live offense and clock, preserving unmatched shots."""

import duckdb
from warehouse.build import DB
from . import CACHE, COURT, RAPM, OUT


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB), read_only=True) as d:
        d.execute("set threads=3;set memory_limit='1900MB';set timezone='UTC'")
        d.execute(f"""copy (
        with led as (select * exclude(o1,o2,o3,o4,o5,d1,d2,d3,d4,d5),
           lag(kind) over w prior_kind,lag(team) over w prior_team,lag(points) over w prior_pts
           from '{COURT}/chains.parquet'
           window w as (partition by game_id,q order by source_row))
        select * exclude(prior_kind,prior_team,prior_pts),
        case when prior_team is null or prior_team=team then 0 when prior_kind=0 then 1
             when prior_pts=0 then 2 else 3 end::smallint inbound
        from led order by game_id,source_row) to '{CACHE}/states.parquet' (format parquet)""")
        for y in range(2015, 2027):
            d.execute(f"""copy (with raw as (
              select v.*,e.team_id::int team,e.period q,if(e.period<=4,720*e.period,2880+300*(e.period-4))-e.time sec,
              e.shot_distance::int distance,e.x::int x,e.y::int y,
              case when regexp_matches(upper(e.sub_type),'DUNK') then 1
               when regexp_matches(upper(e.sub_type),'LAYUP|TIP|FINGER ROLL') then 2
               when regexp_matches(upper(e.sub_type),'HOOK|FLOAT') then 3
               when regexp_matches(upper(e.sub_type),'STEP BACK|PULLUP|PULL-UP|FADEAWAY') then 4
               else 0 end::smallint style,
              e.action_type='Free Throw' and not contains(upper(e.description),'MISS') ft_made,
              regexp_matches(upper(e.description),'TECHNICAL|CLEAR PATH|FLAGRANT') separate
              from '{RAPM}/events_{y}.parquet' v join events e using(game_id,action_id) where e.season={y}
            ), matched as (
              select r.*,p.source_row,p.inbound,p.start_sec,r.sec-p.end_sec as remain
              from raw r left join (select * from '{CACHE}/states.parquet' where season={y}) p
              on r.game_id=p.game_id and r.q=p.q and r.team=p.team
              and r.sec between p.end_sec-.5 and p.start_sec+.5 and not (r.ft and r.separate)
              qualify row_number() over(partition by r.game_id,r.action_id order by abs(r.sec-p.end_sec),p.source_row)=1)
              select * exclude(remain),{y} season from matched order by available_at,game_id,action_id)
              to '{CACHE}/actions_{y}.parquet' (format parquet)""")
            print(
                y,
                d.sql(
                    f"""select count(*),countif(shot),countif(shot and source_row is not null),countif(shot and distance is null),countif(shot and style=1) from '{CACHE}/actions_{y}.parquet'"""
                ).fetchall(),
                flush=True,
            )


if __name__ == "__main__":
    run()
