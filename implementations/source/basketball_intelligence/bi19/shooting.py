from common import *
import numpy as np,pandas as pd
from scipy.special import expit,logit
db=connect();q=db.execute
q(f"""create view shots as from '{parentdir}/shots.parquet';
create table teams as select game_id,control,team_id from controls;
create table allshots as select season,game_id,action_id,control,j,team_id,v,z,family,hit,comp,tier,pvalue,pzone,pspace,pneutral,pperson from shots join teams using(game_id,control)""")
def fit(df,offset,local):
 # Block Newton solve for one global player term and seven offsets per player
 players,i=np.unique(df.j.to_numpy(),return_inverse=True)
 n=len(players);z=i*7+df.z.to_numpy(int)
 x=logit(df[offset].to_numpy());y=df.hit.to_numpy()
 a=np.zeros(n);u=np.zeros((n,7))
 def group(w):return np.bincount(z,w,minlength=n*7).reshape(n,7)
 for step in range(18):
  p=expit(x+a[i]+u.ravel()[z]);r=group(y-p);h=group(p*(1-p))
  d=h+1/.15**2
  gu=r-u/.15**2
  den=h.sum(1)+25
  score=r.sum(1)-25*a
  if local:
   den-=(h*h/d).sum(1);score-=(h*gu/d).sum(1)
  da=score/den
  du=(gu-h*da[:,None])/d if local else u*0
  a+=da;u+=du
  if max(np.abs(da).max(),abs(du).max())<1e-7:break
 else:raise RuntimeError('Newton')
 return players,a,u,den,d,h,group(np.ones(len(y)))
for yr in range(2015,2027):
 past=q(f"select j,z,hit,pneutral,pspace,team_id from allshots where season<{yr} and comp='regular_season' and tier='strict'").df()
 t=q(f"from allshots where season={yr} order by game_id,action_id").df()
 for name,offset,local in [('global_only','pneutral',False),('spatial_fit','pspace',True),('hier','pneutral',True)]:
  t[name]=t[offset]
  if not len(past):
   t['cold']=True;t['new_team']=False;t['prior_sd']=.25;continue
  ids,a,u,den,d,h,count=fit(past,offset,local)
  i=pd.Index(ids).get_indexer(t.j)
  z=t.z.to_numpy(int);known=i>=0
  t[name]=expit(logit(t[offset])+np.where(known,a[i]+u[i,z],0))
  if name=='hier':
   t['cold']=~known
   t['new_team']=known&~pd.MultiIndex.from_frame(t[['j','team_id']]).isin(pd.MultiIndex.from_frame(past[['j','team_id']]))
   sd=np.sqrt(1/d+(1-h/d)**2/den[:,None])
   t['prior_sd']=np.where(known,sd[i,z],.25)
   np.savez_compressed(out/f'model{yr}.npz',ids=ids,a=a,u=u,sd=sd,attempts=count)
   state=pd.DataFrame(dict(j=ids,player_logit=a,se=1/np.sqrt(den),zones20=(count[:,1:]>=20).sum(1),total=count.sum(1)))
   state.to_csv(out/f'talent{yr}.csv',index=False)
 assert t[['hier','global_only','spatial_fit']].notna().all().all()
 db.register('scored',t)
 q(f"""copy (select *,v*hier as predicted_points,v*(hit-hier) as residual,null::double as regret from scored) to '{out}/shot{yr}.parquet' (format parquet)""")
 db.unregister('scored')
 print(yr,len(t),flush=True)
q(f"create view cases as from '{out}/shot*.parquet'")
assert q('select count(*),count(regret) from cases').fetchone()==(2434129,0)
keys=['pvalue','pzone','pspace','pneutral','pperson','global_only','spatial_fit','hier']
q(f"""copy (select season,comp,tier,game_id,cold,new_team,count(*) n,
{','.join(f'sum((hit-{x})^2) b_{x},sum(-if(hit=1,ln({x}),ln(1-{x}))) l_{x}' for x in keys)}
from cases group by all order by all) to '{out}/losses.csv' (header);
copy (select season,comp,tier,floor(hier*10) bin,count(*) n,avg(hier) p,avg(hit) y from cases group by all order by all) to '{out}/calibration.csv' (header);
copy (select season,comp,tier,z,family,count(*) n,avg(v*hier) selected_value,avg(residual) residual from cases group by all order by all) to '{out}/selected.csv' (header)""")
