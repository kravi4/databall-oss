from base import *
q(f"""create table start as select season,1-fold%2 part,avg(pts) v0 from live join folds using(game_id) group by all;
create table a as select s.game_id,s.control,s.season,s.action_id,s.j,s.v,s.z,s.family,s.hit,s.pneutral,s.passer,
 fold%2 part,step,previous_action,uncertain,least(step,3) stage,l.pts y,s.hit*s.v reward,
 sum(s.hit*s.v) over(partition by s.game_id,s.control order by step)-s.hit*s.v priorfg
 from '{v}/shots.parquet' s join '{prior}/actions.parquet' t using(game_id,control,action_id)
 join folds using(game_id) join live l using(game_id,control);
 create table zones as select season,1-part part,v,z,avg(hit) pz from a group by all;
 create table types as select season,1-part part,v,z,family,count(*) nt,sum(hit) ht from a group by all;
 create table players as select season,1-part part,v,z,family,j,count(*) nj,sum(hit) hj from a group by all;
 create table stages as select season,1-part part,v,z,family,stage,count(*) ns,sum(y-priorfg) sy from a where uncertain=0 group by all;
 create table estimates as select a.*,v0,coalesce(pz,.45) basep,(coalesce(ht,0)+100*basep)/(coalesce(nt,0)+100) pt,
 (coalesce(hj,0)+40*pt)/(coalesce(nj,0)+40) ph,(coalesce(sy,0)+100*v0)/(coalesce(ns,0)+100) state
 from a join start using(season,part) left join zones using(season,part,v,z) left join types using(season,part,v,z,family)
 left join players using(season,part,v,z,family,j) left join stages using(season,part,v,z,family,stage);
 copy (select season,game_id,action_id,control,z,v,ph,pt,basep,hit from estimates order by game_id,action_id) to '{d}/quality.parquet' (format parquet);
 copy (select season,count(*) n,avg((basep-hit)^2) zone_brier,avg((pt-hit)^2) type_brier,avg((ph-hit)^2) shooter_brier,avg((pneutral-hit)^2) inherited,avg(ph-hit) bias from estimates group by all order by season) to '{d}/brier.csv' (header);
 create table moves as with m as (select *,state+priorfg-lag(state+priorfg,1,v0) over(partition by game_id,control order by step) gain,
 max(step) over(partition by game_id,control) laststep,lag(j) over(partition by game_id,control order by step) prevj from estimates where uncertain=0)
 select game_id,control,action_id,previous_action,j,prevj,passer,step,gain,state,priorfg,reward,
 if(step=laststep,y-priorfg-state,0) terminal,
 if(passer is null,0,gain/2) assist_share,
 gain-assist_share shooter_share,if(prevj is null,0,gain/3) decay_previous,gain-decay_previous decay_current
 from m;
 copy (from moves order by game_id,control,step) to '{d}/moves.parquet' (format parquet);
 create table balance as with t as (select game_id,control,sum(gain) gain,sum(terminal) terminal from moves group by all)
 select l.*,v0,coalesce(gain,0) change,coalesce(terminal,0) closeout,if(gain is null,pts-v0,0) unresolved from live l join folds using(game_id) join start on start.season=l.season and part=fold%2 left join t using(game_id,control);
 copy (from balance order by game_id,control) to '{d}/balance.parquet' (format parquet)""")
assert q('select count(*),count(distinct (game_id,action_id)) from estimates').fetchone()==(2434129,2434129)
assert not q('from moves where abs(gain-assist_share-shooter_share)>1e-8 or abs(gain-decay_current-decay_previous)>1e-8').fetchone()
assert not q('from balance where abs(pts-v0-change-closeout-unresolved)>1e-8').fetchone()
print(q("select count(*),countif(n=0),countif(n>1),countif(unresolved<>0) from balance").fetchone())
print(q('select count(*),countif(passer is not null),countif(prevj is not null) from moves').fetchone())
