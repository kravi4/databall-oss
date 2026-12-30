from common import *
import pandas as pd,numpy as np
db=connect();q=db.execute
# Reconstruct membership with BI18 position definition and weighted game x position counts
q(f"""attach '../../var/databall.duckdb' as src (read_only);
create table pos as select teamid team,player_id pid,min(left(position,1)) rolecode from src.main.season_rosters where end_year=2026 and left(position,1) in ('F','G','C') group by all having count(distinct left(position,1))=1;
create table ro as select team,map(list(pid),list(rolecode)) roles from pos group by team;
create table eligible as with a as (select r.game_id,r.control,r.team,r.five,c.defense_team_id opp,c.period_no,c.b,c.e,c.control_points team_pts,
list_contains(five,1641705)::int arm,
len(list_filter(five,lambda x:roles[x]=roles[1641705])) k,
list_filter(five,lambda x:x<>1642264 and roles[x]=roles[1641705])[1] alt
from '{old}/keys2026.parquet' r join controls c using(game_id,control) join ro using(team)
where r.keep and c.tier_a='strict' and c.competition='regular_season' and list_contains(five,1642264) and list_count(list_transform(five,lambda x:roles[x]))=5 and roles[1641705] is not null)
select *,list_filter(five,lambda x:x<>1642264 and x<>if(arm=1,1641705,alt)) rest,
least(n,n2)::double/n w from (select *,
count(*) over(partition by game_id,k,arm) n,count(*) over(partition by game_id,k)-n n2 from a)
where n2>0;
create table ca as select * from '{parentdir}/shots.parquet' where season=2026 and j=1642264;
create table opps as select defense_team_id opp,avg(control_points) prior_defense from controls join '{old}/keys2025.parquet' using(game_id,control) where keep and competition='regular_season' and tier_a='strict' group by all;
create table audit as with shots as (select game_id,control,count(*) fga,countif(z=1) rim,countif(z=0 and v=2) uncertain,countif(family=1) dunk,
sum(v*pneutral) expected,sum(v*(hit-pneutral)) execution,sum(v*hit) actual,countif(ast=1 and hit=1) marked,
countif(z=1 and family=1) both_n
from ca group by all)
select a.*,o.prior_defense,if(b>=e and e>=0,(b-e<=7)::int,null) quick,
{','.join(f'coalesce(s.{k},0) {k}' for k in 'fga rim uncertain dunk expected execution actual marked both_n'.split())}
from eligible a left join shots s using(game_id,control) left join opps o using(opp);
copy (select a.game_id,a.control,c.action_id,cast(a.period_no as int) period_no,l.sec,l.description,c.z,c.family,c.hit,c.v,c.pneutral,c.ast from audit a join ca c using(game_id,control) join links l on l.game_id=a.game_id and l.action_id=c.action_id order by all) to '{out}/castle_shots.csv' (header);
copy (select *,if(arm=1,1,-1)*100*w*rim/sum(w) over(partition by arm) rim_contribution,
if(arm=1,1,-1)*100*w*dunk/sum(w) over(partition by arm) dunk_contribution from audit order by game_id,control) to '{out}/castle_controls.csv' (header);
copy (select game_id,k,arm,alt,five,sum(w) mass,sum(w*rim) close_count,sum(w*dunk) dunk_count from audit group by all order by all) to '{out}/castle_lineups.csv' (header)""")
exact=q("with x as (select game_id,k,rest,least(countif(arm=1),countif(arm=0)) mass from audit group by all) select sum(mass) from x").fetchone()[0]
c=q("from audit order by game_id,control").df()
assert not c.duplicated(['game_id','control']).any() and c.quick.notna().all()
c['one']=1;c['quick_rim']=c.quick*c.rim;c['slow_rim']=c.rim-c.quick_rim
keys='one fga rim dunk expected execution team_pts uncertain quick quick_rim slow_rim prior_defense marked both_n actual'.split()
g=c[keys].multiply(c.w,axis=0).groupby([c.game_id,c.arm]).sum()
assert g.prior_defense.sum()>0 and c.prior_defense.notna().all()
g.to_csv(out/'castle_games.csv')
a=g.to_numpy().reshape(-1,2,len(keys));m=a.sum(0);assert np.allclose(a[:,0,0],a[:,1,0])
def diff(t):return t[...,1,:]-t[...,0,:]
rate=100*m/m[:,0,None]
d=diff(rate);share=m/m[:,1,None]
rep=[round(d[1],1),round(diff(share)[4],3),round(diff(share)[5],4),round(diff(share)[2]*100,1),round(diff(share)[3]*100,1),round(d[6],1),exact]
print('replication',rep,flush=True)
assert np.allclose(rep,[-5.6,.143,-.0002,16.6,12.2,13.6,37])
assert np.isclose(d[11],0)
rng=np.random.default_rng(1901)
boots=rng.multinomial(len(a),np.ones(len(a))/len(a),2000)@a.reshape(len(a),-1)
boots=boots.reshape(-1,2,len(keys))
lo,hi=np.quantile(diff(100*boots/boots[:,:,:1]),[.025,.975],axis=0)
null=rng.choice([-1,1],(9999,len(a)))@diff(a)
p=(1+(abs(null)>=abs(diff(m))-1e-10).sum(0))/10000
t=m-a
loo=diff(100*t/t[:,:,:1])
z=pd.DataFrame(dict(off=rate[0],on=rate[1],delta=d,low=lo,high=hi,loo_min=loo.min(0),loo_max=loo.max(0)),index=keys)
pv=pd.Series(p,index=keys)[['rim','dunk','fga','expected']].sort_values()
z['p']=pv;z['holm']=np.minimum(1,np.maximum.accumulate(pv*np.arange(4,0,-1)))
z.to_csv(out/'castle.csv')
print(len(a),len(c),m[:,0],z.round(4).to_string())
print('volume, mix, lower, upper',d[1]*share[:,2].mean(),diff(share)[2]*rate[:,1].mean(),d[2]-rate[0,7],d[2]+rate[1,7])
assert np.isclose(d[1]*share[:,2].mean()+diff(share)[2]*rate[:,1].mean(),d[2])
print('games most positive and negative',g.rim.unstack().diff(axis=1)[1].sort_values().iloc[[0,-1]])
