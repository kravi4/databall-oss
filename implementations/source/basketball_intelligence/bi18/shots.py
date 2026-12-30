from common import *
db=connect()
q=db.execute
out.mkdir(exist_ok=True)
q(f"""create table keys0 as from '{old}/keys*.parquet' where keep;
create table ev as
with a as (select r.season,r.game_id,r.control,r.person_id j,r.action_id,r.action_type typ,r.pts,
c.competition comp,c.tier_a tier,l.shot_value v,l.shot_distance dist,l.x,l.y,sqrt(l.x::double^2+l.y::double^2)/10 rad,
coalesce(l.sec<=4,false)::int late,
case when l.sub_type ilike '%dunk%' then 1 when l.sub_type ilike '%layup%' then 2 when l.sub_type ilike '%hook%' then 3 else 0 end family,
coalesce(l.description ilike '% AST)%',false)::int ast
from events r join keys0 using(game_id,control) join controls c using(game_id,control)
join links l on l.game_id=r.game_id and l.action_id=r.action_id
where r.season between 2015 and 2026)
select *,typ in ('Made Shot','Missed Shot') shot, (typ='Made Shot')::int hit,
case when rad is null or dist is null or abs(x)>250 or y not between -52.5 and 887.5 or rad=0 or abs(rad-dist)>2 or (v=3 and (dist=0 or (rad<21.75 and abs(x)<200))) or (v=2 and (rad>25.75 or abs(x)>240)) then 0
when v=2 then if(rad<=4,1,if(rad<14,2,3)) when rad>=40 then 6 when y<=87.5 then 4 else 5 end z,
if(z=0,0,least(9,floor(rad/4))::int*3+sign(x)) cell
from a""")
print(q("select typ,count(*),sum(pts) from ev group by all").fetchall(),flush=True)
assert not q("from ev where shot and (v is null or v not in (2,3) or pts<>v*hit) limit 1").fetchone()
assert not q("select game_id,action_id from ev group by all having count(*)>1 limit 1").fetchone()
q("create table attempts as from ev where shot")
for k,fields,prior,n in [('value','v','if(v=2,.5,.33)',100),('zone','v,z','pvalue',100),('space','v,z,cell','pzone',60),('neutral','v,z,cell,late,family','pspace',40),('person','v,z,j','pneutral',60)]:
 q(f"""create or replace table train as select season,{fields},sum(hit) h,count(*) nn from attempts where tier='strict' and comp='regular_season' group by all;
 create or replace table state as select y.season,{fields},sum(h) h,sum(nn) nn from train t join (select unnest(range(2015,2027)) season) y on t.season<y.season group by all;
 copy (from state order by all) to '{out}/fit_{k}.parquet' (format parquet);
 create or replace table attempts as select a.*,(coalesce(h,0)+{n}*{prior})/(coalesce(nn,0)+{n}) p{k} from attempts a left join state using(season,{fields})""")
 print(k,flush=True)
q(f"""copy (from attempts order by season,game_id,action_id) to '{out}/shots.parquet' (format parquet);
copy (select game_id,control,j,sum(pts) points,countif(typ='Free Throw') ft,countif(typ='Turnover') tov from ev group by all order by all) to '{out}/points.parquet' (format parquet)""")
