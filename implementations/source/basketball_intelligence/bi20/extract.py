from common import *
import pandas as pd
db=connect();q=db.execute
q(fr"""attach '../../var/databall.duckdb' as src (read_only);
create table pos as select end_year::int season,teamid::bigint team,player_id::bigint pid,min(left(position,1)) rolecode from src.main.season_rosters where end_year between 2015 and 2026 and left(position,1) in ('F','G','C') group by all having count(distinct left(position,1))=1;
create table ro as select season,team,map(list(pid),list(rolecode)) roles from pos group by all;
create table names as select season,pid,player,regexp_replace(lower(strip_accents(regexp_replace(player,' (Jr[.]?|Sr[.]?|II|III|IV|V)$',''))),'[^a-z]','','g') fullkey,
regexp_replace(lower(strip_accents(regexp_extract(regexp_replace(player,' (Jr[.]?|Sr[.]?|II|III|IV|V)$',''),'([^ ]+)$',1))),'[^a-z]','','g') lastkey from '{old}/names.csv';
create table dict as select season,map(list(pid),list(lastkey)) lastnames,map(list(pid),list(fullkey)) fullnames from names group by all;
create table ids as select d.id,d.season,d.team,d.comp,d.tier,d.i,d.j,d.mass,d.m01,d.m02,x.player srcname,y.player dstname,p.rolecode ir,z.rolecode jr,c.coach from '{parentdir}/ids.parquet' d left join names x on x.pid=d.i and x.season=d.season left join names y on y.pid=d.j and y.season=d.season left join pos p on p.pid=d.i and p.team=d.team and p.season=d.season left join pos z on z.pid=d.j and z.team=d.team and z.season=d.season left join (select end_year season,team_id team,min(coach) coach from src.main.coaches where end_year between 2015 and 2026 group by all having count(distinct coach)=1) c on c.season=d.season and c.team=d.team where d.matched_ok;
copy (from ids order by id) to '{out}/ids.csv' (header);
create table live as select c.game_id,c.control,c.season,r.team,r.five,c.tier_a tier,c.competition comp,c.defense_team_id opp,c.period_no period,c.b,c.e,c.control_points pts from controls c join '{old}/keys*.parquet' r using(game_id,control) where keep;
create table shot as with raw as (
 select s.season,s.comp,s.tier,s.game_id,s.control,s.action_id,s.j,s.hit,s.v,s.z,s.family,s.pneutral,s.ast,l.sub_type label,l.sec,l.description,
 regexp_replace(lower(strip_accents(regexp_extract(l.description,'\(([^()]+?) [0-9]+ AST\)',1))),'[^a-z]','','g') creditkey,
 a.team,a.five,a.opp,a.period,a.b,a.e,
 coalesce(l.sub_type ilike '%cutting%',false)::int cut,(s.family=1)::int dunk,(s.family=2 and s.ast=1 and s.hit=1)::int layup,
 coalesce(replace(l.sub_type,'-',' ') ilike '%alley oop%',false)::int lob,(s.z=1)::int rim
 from '{parentdir}/shots.parquet' s join live a using(game_id,control) join links l on l.game_id=s.game_id and l.action_id=s.action_id),
 tmp as (select raw.*,list_filter(five,lambda x:x<>j and (lastnames[x]=creditkey or fullnames[x]=creditkey)) candidates
 from raw join dict using(season))
 select *,if(creditkey<>'' and hit=1 and len(candidates)=1,candidates[1],null) passer from tmp;
copy (from shot order by game_id,action_id) to '{out}/shots.parquet' (format parquet);
copy (select season,comp,tier,count(*) fga,sum(hit) makes,sum(ast) marked,count(passer) linked,sum(cut) cut,sum(dunk) dunk,sum(lob) lob,sum(layup) layup,sum(rim) rim from shot group by all order by all) to '{out}/flow.csv' (header);
""")
assert q('select count(*),count(distinct (game_id,action_id)) from shot').fetchone()==(2434129,2434129)
assert q('select count(*),count(distinct id) from ids').fetchone()==(23075,23075)
splits=q('select distinct game_id from live order by all').df()
splits['fold']=splits.game_id.map(split)
db.register('folds',splits)
q(f"copy folds to '{out}/splits.csv' (header)")
print('shots and ids verified',flush=True)
for y in range(2015,2027):
 q(f"""create or replace table ctx as select id,game_id,p.k,p.n1,p.n0,least(p.n1,p.n0) m,i,j,ir,team from '{old}/pairs{y}.parquet' p join ids using(season,comp,tier,team,i,j) where k>=1 and least(p.n1,p.n0)>0;
 create or replace table witness as with marked as (select s.*,list_transform(five,lambda x:roles[x]) codes from shot s join ro using(season,team) where season={y})
 select c.id,s.game_id,s.control,s.action_id,s.j,c.i,s.v,s.hit,s.pneutral,s.passer,s.cut,s.dunk,s.layup,s.lob,s.rim,c.k,
 list_contains(s.five,c.i)::int arm, if(arm=1,m/n1,m/n0) w
 from marked s join ctx c using(game_id,j,team)
 where list_count(codes)=5 and len(list_filter(codes,lambda x:x=c.ir))=c.k;
 copy (from witness order by id,game_id,action_id) to '{out}/events{y}.parquet' (format parquet);
 create or replace table games as with exp as (select id,game_id,sum(m) mass,sum(n1) n1,sum(n0) n0 from ctx group by all),
 obs as (select id,game_id,{','.join(f'sum(if(arm={side},w*({expr}),0)) {metric}{side}' for metric,expr in [('fga','1'),('direct','(passer=i)::int')]+[(k,k) for k in metrics] for side in range(2))}
 from witness group by all)
 select exp.*,fold,{','.join(f'coalesce({m}{s},0) {m}{s}' for m in ['fga','direct']+metrics for s in range(2))}
 from exp join folds using(game_id) left join obs using(id,game_id);
 copy (from games order by id,game_id) to '{out}/game{y}.parquet' (format parquet)""")
 assert not q('select id from games join ids using(id) group by id having sum(games.mass)<>min(ids.mass) or abs(100*sum(fga1-fga0)/sum(games.mass)-min(m02))>1e-7 or sum(direct0)>0').fetchone()
 print(y,q("select count(distinct id),count(*) from games").fetchone(),flush=True)
