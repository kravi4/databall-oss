from common import *
import pandas as pd,numpy as np
db=connect();q=db.execute
q(f"""create table cases as select a.*,k.team,k.five from '{prior}/team*.parquet' a join '{old}/keys*.parquet' k using(game_id,control);
create table line as select distinct season,team,five from cases;
create table agg as with roster as (select *,unnest(five) i from line),
ordered as (select *,unnest(five) j from roster),
p as (select season+1 season,team,i,j,sum(pool) filter(where metric='rim') rim,sum(pool) filter(where metric='dunk') dunk
from '{out}/pooled.csv' a join '{out}/ids.csv' b using(id) where tier='strict' and comp='regular_season' group by all)
select season,team,five,coalesce(sum(rim),0)/400 rim,coalesce(sum(dunk),0)/400 dunk from ordered left join p using(season,team,i,j) where i<>j group by all""")
b=q("select season,game_id,control,comp,tier,pts,rapm,raw,pooled,rim,dunk from cases join agg using(season,team,five) order by season,game_id,control").df()
assert len(b)==2656895-211091
coefs=[]
for y in range(2017,2027):
 p=b.query("season<@y and tier=='strict' and comp=='regular_season'")
 X=p[['rim','dunk']].values
 coef=np.linalg.solve(X.T@X+np.eye(2),X.T@(p.pts-p.rapm).values)
 coefs.append([y,*coef])
 b.loc[b.season==y,'aug']=b.rapm+b.rim*coef[0]+b.dunk*coef[1]
pd.DataFrame(coefs,columns=['year','rim','dunk']).to_csv(out/'coef.csv',index=False)
db.register('panel',b)
q(f"""copy panel to '{out}/team_predictions.parquet' (format parquet);
copy (select season,tier,comp,game_id,count(*) n,{','.join('sum(('+k+'-pts)^2) l_'+k for k in ['rapm','raw','pooled','aug'])}
from panel where season>=2017 group by all order by all) to '{out}/team_games.csv' (header)""")
r=b.query("tier=='strict' and comp=='regular_season' and season>=2017")
print(len(r),{k:float(np.sqrt(((r[k]-r.pts)**2).mean())) for k in ['rapm','raw','pooled','aug']})
print(q(f"select metric,count(*),countif(eligible),countif(shortlist),countif(repeated and shortlist) from '{out}/search.parquet' group by all").fetchall())
