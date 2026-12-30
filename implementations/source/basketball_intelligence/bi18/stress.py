from common import *
import numpy as np, pandas as pd
db=connect();q=db.execute
# Reconstruct from the retained controls with an independent join and arm totals
sql=Path('distribution.py').read_text().split('q(f"""',1)[1].split('copy (from shares')[0]
q(sql.format(out=out,old=old))
q(f"""create table checks as select c.id,c.arm,c.game_id,
sum(w) attempts,sum(w*v*hit) pts,sum(w*pneutral*v) quality,sum(w*pspace*v) spatial,
sum(w*pzone*v) zonal,sum(w*(z=0)::int) missing,sum(w*(z=1)::int) rim,
sum(w*if(z=0,0,pneutral*v)) known,sum(w*if(z=0,v,0)) cap,
sum(w*(family=1)::int) dunks
from candidates c join '{out}/shots.parquet' s using(game_id,control,j)
group by all;
copy (from checks order by all) to '{out}/shotcheck.csv' (header);
create table rates as with y as (select a.season,p,sum(coalesce(points,0)) pts,count(*) n from
(select season,game_id,control,unnest(five) p from all5) a left join (select *,j p from '{out}/points.parquet') b using(game_id,control,p)
group by all) select season+1 season,p,pts/n rate,n from y where n>=200;
copy (with base as (select id,arm,season,game_id,control,min(w) w,min(tp) tp,sum(rate) pred,count(rate) nr from credit left join rates using(season,p) group by all),
a as (select *,sum(w) filter(where nr=5) over(partition by id,game_id,arm) mass from base),
b as (select *,min(mass) over(partition by id,game_id) common_mass,count(distinct arm) over(partition by id,game_id) arms from a where nr=5),
c as (select id,season,arm,game_id,count(*) n,sum(w*common_mass/mass) m,sum(w*common_mass/mass*tp) observed,sum(w*common_mass/mass*pred) expected
from b where arms=2 group by all),
d as (select id,season,arm,sum(n) n,sum(m) m,count(*) games,sum(m)^2/sum(m*m) ess,
100*sum(observed)/sum(m) obs,100*sum(expected)/sum(m) pred from c group by all)
select id,season,min(n) n,min(games) games,min(ess) ess, min(n)>=200 and min(games)>=10 and min(ess)>=8 ok,
if(ok,sum((2*arm-1)*obs),null) actual_delta,if(ok,sum((2*arm-1)*pred),null) additive_delta,actual_delta-additive_delta residual
from d group by id,season order by all) to '{out}/additive.csv' (header)""")
h=q("select * from checks order by id,game_id,arm").df()
r=pd.read_csv(out/'comparisons.csv').query("mode=='role'").set_index('id')
rows=[]
for num,g in h.groupby('id'):
 a=g.groupby('arm').sum(numeric_only=True)
 v=r.loc[num]
 assert np.isclose(a.at[1,'attempts'],v.FGA1) and np.isclose(a.at[0,'attempts'],v.FGA0)
 if not v.shot_ok:continue
 a=a.div(a.attempts,axis=0)
 z=a.loc[1]-a.loc[0]
 assert np.isclose(z.quality,v.quality) and np.isclose(z.pts,2*v.eFG)
 placed=a.known/(1-a.missing)
 rows.append([num,z.quality,z.spatial,z.zonal,z.rim,z.dunks,a.missing[0],a.missing[1],placed[1]-placed[0],z.known-a.cap[0],z.known+a.cap[1]])
s=pd.DataFrame(rows,columns='id neutral spatial zone rim dunk missing0 missing1 placed min_delta max_delta'.split())
s.to_csv(out/'robustness.csv',index=False)
print(s.tail(3).round(4).to_string(index=False))
print(pd.read_csv(out/'additive.csv').tail(3))
