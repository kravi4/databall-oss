from base import *
q("""attach '../../var/databall.duckdb' as src (read_only);
create table roles as select season,team,map(list(pid),list(code)) roles from
(select end_year season,teamid team,player_id pid,min(left(position,1)) code from src.main.season_rosters where end_year between 2015 and 2026 and left(position,1) in ('G','F','C') group by all having count(distinct left(position,1))=1) group by all""")
for y in range(2015,2027):
 q(f"""create or replace table obs as select game_id,control,team,five,pts,attempts,ft,loss,defense_team_id opp,
 list_transform(five,lambda z:roles[z]) codes from live l join '{old}/keys{y}.parquet' using(game_id,control)
 join (select game_id,control,defense_team_id from '{root}/bi01c-v3/ledger.parquet' where season={y}) using(game_id,control)
 join roles using(team,season) where keep and complete;
 create or replace table blocks as with agg as (select game_id,team,five,codes,opp,count(*) size,sum(pts) total,sum(attempts) shots,sum(ft) throws,sum(loss::int) losses from obs group by all),
 player as (select game_id,five,person_id,sum(r.pts) points,countif(action_type in ('Made Shot','Missed Shot')) fga,countif(action_type='Free Throw') fta
 from obs join '{root}/bi01c-v3/revised.parquet' r using(game_id,control) where r.season={y} and person_id>0 group by all),
 p as (select game_id,five,map(list(person_id),list(points)) scores,map(list(person_id),list(fga)) att,map(list(person_id),list(fta)) foul from player group by all)
 select *,unnest(five) j from agg left join p using(game_id,five);
 create or replace table panel as select c.id,game_id,k,arm,m,n,i,blocks.j,opp,five,size,total,shots,throws,losses,
 coalesce(scores[i],0) src,coalesce(scores[c.j],0) rec,coalesce(foul[c.j],0) fta,coalesce(att[c.j],0) fga,
 list_sum(list_transform(five,lambda t:coalesce(scores[t],0))) credited,scores
 from blocks join '{parent}/cell{y}.parquet' c using(game_id,team,j)
 where list_contains(five,i)::int=arm and len(list_filter(codes,lambda t:t=ir))=k;
 copy (select id,game_id,k,arm,m,n,opp,sum(size) cnt,{','.join('sum('+a+') '+a for a in 'total shots throws losses src rec fta fga credited'.split())}
 from panel group by all order by all) to '{d}/team{y}.parquet' (format parquet);
 """)
 assert not q(f"""from '{parent}/cell{y}.parquet' c full join '{d}/team{y}.parquet' t using(id,game_id,k,arm) where cnt is distinct from c.n or rec<>if(arm=1,p1,p0) or fga<>attempts or credited>total""").fetchone(),y
 q(f"""copy (with exploded as (select *,unnest(five) pid from panel)
 select id,pid,sum(if(arm=1,1,-1)*m/n*coalesce(scores[pid],0)) dp,sum(if(arm=1,1,-1)*m/n*size) dm from exploded where pid<>i and pid<>j group by all order by all) to '{d}/others{y}.parquet' (format parquet)""")
 print(y,flush=True)
