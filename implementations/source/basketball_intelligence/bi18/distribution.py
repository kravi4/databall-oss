from common import *
db=connect();q=db.execute
q(f"""attach '../../var/databall.duckdb' as src (read_only);
create table pos as select end_year::int season,teamid::bigint team,player_id::bigint pid,min(left(position,1)) rolecode
from src.main.season_rosters where end_year between 2015 and 2026 and left(position,1) in ('F','G','C') group by all having count(distinct left(position,1))=1;
create table ro as select season,team,map(list(pid),list(rolecode)) roles from pos group by all;
create table focus as select distinct id,season,team,i,j from '{old}/results/examples.csv' e join '{out}/ids.parquet' d using(team,i,j) where season=year and tier='strict' and comp='regular_season';
create table all5 as select c.season,r.game_id,r.control,r.team,r.five,c.control_points tp,c.attempts ts,c.prior_rebounds reb,c.loss::int loss
from '{old}/keys*.parquet' r join controls c using(game_id,control)
where keep and tier_a='strict' and competition='regular_season';
create table candidates as with a as (select *,list_contains(five,i)::int arm,
 len(list_filter(five,lambda x:roles[x]=roles[i])) k
 from all5 join focus using(season,team) join ro using(season,team)
 where list_contains(five,j) and list_count(list_transform(five,lambda x:roles[x]))=5 and roles[i] is not null)
select * exclude(roles),least(n,n2)::double/n w from (select *,
 count(*) over(partition by id,game_id,k,arm) n,count(*) over(partition by id,game_id,k)-n n2 from a)
where n2>0;
create table roster as select id,season,game_id,control,team,i,j,tp,ts,loss,reb,arm,w,unnest(five) p from candidates;
create table credit as with fg as (select game_id,control,j p,count(*) fga,sum(v*hit) field_pts from '{out}/shots.parquet' group by all)
select r.*,coalesce(points,0) pts,coalesce(ft,0) fta,coalesce(tov,0) turnovers,coalesce(fga,0) attempts,coalesce(field_pts,0) field_points
from roster r left join (select *,j p from '{out}/points.parquet') l using(game_id,control,p) left join fg using(game_id,control,p);
create table totals as select id,season,arm,p,i,j,sum(w) mass,sum(w*pts) pts,sum(w*fta) fta,sum(w*attempts) fga,sum(w*field_points) fg,sum(w*turnovers) tov from credit group by all;
create table shares as select *,fga/sum(fga) over(partition by id,arm) share,pts/sum(pts) over(partition by id,arm) scoring from totals;
copy (from shares order by all) to '{out}/redistribution.csv' (header);
create table team as select id,arm,sum(mass)/5 mass,sum(pts) tp,sum(fga) ts,sum(fg) fg,sum(pts-fg) ftm,sum(fta) fta,sum(tov) turnovers,
sum(share^2) hhi,-sum(if(share>0,share*ln(share),0)) entropy,sum(share) ss,sum(scoring) ps,
sum(if(p=j,pts,0)) recipient,sum(if(p=i,pts,0)) source_pts
from shares group by all;
copy (select * from team join (select id,arm,sum(w*loss) losses,sum(w*reb) prior_rebounds from candidates group by all) using(id,arm) order by all) to '{out}/collective.csv' (header)""")
assert q("select count(*) from team").fetchone()[0]==30
assert not q("""select * from team join (select id,arm,sum(w*ts) a,sum(w*tp) b,sum(w) c from candidates group by all) using(id,arm) where greatest(abs(a-ts),abs(b-tp),abs(mass-c),abs(ss-1),abs(ps-1),abs(fg+ftm-tp))>1e-6""").fetchone()
assert not q(f"select * from team a join '{out}/ids.parquet' b using(id) where abs(a.mass-b.mass)>1e-6").fetchone()
print('30 role arms, weighted player points and attempts, shares, mass and FG+FT all conserved')
