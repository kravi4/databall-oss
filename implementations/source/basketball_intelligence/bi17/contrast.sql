create or replace temp table paired as
with recipients as (select season,game_id,control,comp,tier,team,five,keep,complete,codes,unnest(five) j from sample),
scores as (select game_id,control,person_id j,sum(pts) p,countif(shot) s from credits group by all),
blocks as (select season,game_id,team,comp,tier,five,codes,complete,j,count(*) nt,countif(keep) n,sum(if(keep,coalesce(p,0),0)) p,sum(if(keep,coalesce(s,0),0)) s
from recipients left join scores using(game_id,control,j) group by all),
sources as (select distinct game_id,team,unnest(five) i from sample),
panel as (select b.*,a.i,list_contains(five,a.i) present,
if(complete and rolecode is not null,len(list_filter(codes,lambda z:z=rolecode)),-1) k
from blocks b join sources a using(game_id,team) left join pos on pos.season=b.season and pos.team=b.team and pos.pid=a.i where a.i<>j)
select season,game_id,team,comp,tier,i,j,k,
sum(if(present,n,0))::int n1,sum(if(not present,n,0))::int n0,
sum(if(present,p,0))::int p1,sum(if(not present,p,0))::int p0,
sum(if(present,s,0))::int s1,sum(if(not present,s,0))::int s0,
sum(if(present,nt-n,0))::int u1,sum(if(not present,nt-n,0))::int u0
from panel group by all;
