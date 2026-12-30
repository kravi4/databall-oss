from common import *
db=connect()
q=db.execute
q(f"""attach '../../var/databall.duckdb' as src (read_only);
create table pos as select end_year::int season,teamid::bigint team,player_id::bigint pid,min(left(position,1)) rolecode
from src.main.season_rosters where end_year between 2015 and 2026 and left(position,1) in ('F','G','C') group by all having count(distinct left(position,1))=1;
create view shots as from '{out}/shots.parquet';
create view points as from '{out}/points.parquet';
create table ids as select row_number() over(order by season,comp,tier,team,i,j) id,* from parent;
copy (from ids order by id) to '{out}/ids.parquet' (format parquet);
create table sh as select game_id,control,j,count(*) s,sum(v*hit) fg,sum(v*pneutral) xg,sum(v*pperson) xp,sum(v*pzone) xz,
sum(hit) made,sum(hit*ast) assisted,sum(late) late,sum((v=3)::int) threes,
{','.join(f'countif(z={z}) z{z}' for z in range(7))} from shots group by all""")
for year in range(2015,2027):
 q(f"""create or replace table roster as from '{old}/keys{year}.parquet';
 create or replace table b as with cases as (select c.season,c.game_id,c.control,c.tier_a tier,c.competition comp,r.team,r.five,c.control_points tp,c.attempts ts,c.loss::int loss,c.prior_rebounds reb,unnest(r.five) j
 from roster r join controls c using(game_id,control) where r.keep and c.season={year})
 select season,game_id,team,comp,tier,five,j,count(*) n,sum(tp) tp,sum(ts) ts,sum(loss) loss,sum(reb) reb,
 {','.join(f'coalesce(sum({k}),0) {k}' for k in 'points ft tov s fg xg xp xz made assisted late threes z0 z1 z2 z3 z4 z5 z6'.split())}
 from cases left join points using(game_id,control,j) left join sh using(game_id,control,j) group by all""")
 assert not q("""select game_id,team,five from b group by all having count(*)<>5 or sum(points)<>min(tp) or sum(s)<>min(ts) or sum(s-z0-z1-z2-z3-z4-z5-z6)<>0""").fetchone()
 assert q('select sum(n) from b').fetchone()[0]==5*q('select count(*) from roster where keep').fetchone()[0]
 q(f"""copy (with ro as (select team,map(list(pid),list(rolecode)) roles from pos where season={year} group by team),
 srcs as (select distinct game_id,team,unnest(five) i from roster),
 pre as (select b.*,a.i,a.id,roles,list_contains(five,a.i)::int arm,
 list_filter(five,lambda x: roles[x]=roles[a.i]) samepos,
 if(list_count(list_transform(five,lambda x:roles[x]))=5 and roles[a.i] is not null,len(samepos),-1) k,
 if(arm=1,a.i,list_filter(samepos,lambda x:x<>b.j)[1]) rep,
 list_filter(five,lambda x:x<>b.j and x<>rep) others
 from b join ids a using(season,team,comp,tier,j) join srcs using(game_id,team,i) left join ro using(team))
 select id,game_id,arm,k,rep,others[1] h1,others[2] h2,others[3] h3,n,tp,ts,loss,reb,points,ft,tov,s,fg,xg,xp,xz,made,assisted,late,threes,z0,z1,z2,z3,z4,z5,z6
 from pre order by id,game_id,arm,five) to '{out}/block{year}.parquet' (format parquet)""")
 print(year,q('select sum(n)/5 from b').fetchone(),flush=True)
