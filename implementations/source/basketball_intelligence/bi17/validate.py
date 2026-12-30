"""Direct recount for all displayed pairs from control IDs, avoiding block aggregation."""
import duckdb,csv,json,sys,os
from pathlib import Path
from eligibility import verify,sha
verify()
r=Path('../../var/basketball_intelligence/study060-r1')
a=r/'results'
d=duckdb.connect(config={'threads':2,'memory_limit':'4GB'})
q=d.execute
q("attach '../../var/databall.duckdb' as src (read_only)")
q(f"""create table focus as select distinct year,team,i,j from '{a}/examples.csv';
create table parts as select * from '{r}/pairs*.parquet';
create table checked as with z as (
select f.year,f.team,f.i,f.j,b.game_id,b.control,b.five,b.complete,list_contains(b.five,f.i) arm
from '{r}/keys*.parquet' b join focus f on b.team=f.team
join (select distinct season,game_id,team,i,j from parts where comp='regular_season' and tier='strict') g
on b.game_id=g.game_id and f.year=g.season and g.team=f.team and f.i=g.i and f.j=g.j
where b.keep and list_contains(b.five,f.j)),
pos as (select end_year,teamid,player_id,min(left(position,1)) rolecode from src.main.season_rosters where left(position,1) in ('G','F','C') group by all having count(distinct left(position,1))=1),
roles as (select z.year,z.team,z.i,z.j,z.game_id,z.control,z.arm,if(z.complete and s.rolecode is not null,countif(p.rolecode=s.rolecode),-1) k
from z left join pos s on s.end_year=z.year and s.teamid=z.team and s.player_id=z.i
left join pos p on p.end_year=z.year and p.teamid=z.team and list_contains(z.five,p.player_id) group by z.year,z.team,z.i,z.j,z.game_id,z.control,z.arm,z.complete,s.rolecode),
y as (select game_id,control,person_id,sum(pts) p,countif(action_type in ('Made Shot','Missed Shot')) s from '../../var/basketball_intelligence/bi01c-v3/revised.parquet' where person_id in (select j from focus) group by all)
select year,team,i,j,game_id,k,countif(arm) n1,countif(not arm) n0,sum(if(arm,coalesce(p,0),0)) p1,sum(if(not arm,coalesce(p,0),0)) p0,sum(if(arm,coalesce(s,0),0)) s1,sum(if(not arm,coalesce(s,0),0)) s0
from roles left join y on y.game_id=roles.game_id and y.control=roles.control and j=person_id group by year,team,i,j,roles.game_id,k
""".replace('select year,team,i,j,game_id,k,countif','select year,team,i,j,roles.game_id,k,countif'))
assert not q("""with expected as (select season,team,i,j,game_id,k,n1,n0,p1,p0,s1,s0 from parts join focus using(team,i,j) where year=season and comp='regular_season' and tier='strict' and n1+n0>0)
select * from ((from expected except all from checked) union all (from checked except all from expected))""").fetchone()
print('Direct context checks',q('select count(*),sum(n1+n0) from checked').fetchall())
assert not q("select season,team,comp,tier,i,j,k,game_id from parts group by all having count(*)>1").fetchone()
assert not q(f"""select season,comp,tier from parts group by all having sum(n1)<>20*(select retained from '{r}/flow*.csv' f where f.season=parts.season and f.comp=parts.comp and f.tier=parts.tier)""").fetchone()
assert not q(f"select * from '{a}/local.parquet' where (raw_ok=false and raw01 is not null) or (matched_ok=false and m02 is not null)").fetchone()
print('All 12 seasons. 20 ordered on-court edges per retained possession. No duplicate game-context keys.')
