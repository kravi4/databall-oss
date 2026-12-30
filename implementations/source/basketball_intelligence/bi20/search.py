from common import *
import pandas as pd,numpy as np
from scipy.stats import binom
db=connect();q=db.execute;q("set threads=1")
def stats(where):
 rows=[]
 for k in metrics:
  rows.append(q(f"""with obs as (select id,mass,{k}1 x,{k}0 y,{k}1-{k}0 d from games where {where}),
 sums as (select id,count(*) g,sum(mass) m,m^2/sum(mass^2) ess,sum(x) on_n,sum(y) off_n,100*sum(d)/m delta,
 countif(d>1e-10) pos,countif(d< -1e-10) neg,sum(d*d) dd,sum(d*mass) dm,sum(mass^2) mm from obs group by id)
 select id,'{k}' metric,g,m,ess,on_n,off_n,delta,pos,neg,
 if(g>1,100*sqrt(g/(g-1)*greatest(0,dd-2*dm*delta/100+mm*(delta/100)^2))/m,null) se from sums order by id""").df())
 return pd.concat(rows,ignore_index=True)
def by(p):
 order=np.argsort(p);n=len(p);h=(1/np.arange(1,n+1)).sum()
 result=np.ones(n)
 result[order]=np.minimum(1,np.minimum.accumulate((p[order]*n*h/np.arange(1,n+1))[::-1])[::-1])
 return result
q(f"create table games as from '{out}/game*.parquet'")
assert q("select count(distinct id),count(*)-count(distinct (game_id,id)) from games").fetchone()==(23075,0)
ids=pd.read_csv(out/'ids.csv')
ids['novel']=(ids.season==ids.groupby(['i','j','team']).season.transform('min')).astype(int)
key=['id','metric']
r=ids.drop(columns=['m01','m02','srcname','dstname','coach','mass']).merge(pd.DataFrame(dict(metric=metrics)),how='cross').merge(stats('fold<6'),how='left',on=key)
r['eligible']=(r.g>=4)&(r.ess>=3)&(r.m>=30)
r['persist']=np.where(r.delta>0,r.pos,r.neg)/r.g
d=r.delta.abs()
r['score']=(d/(1+r.se)*np.sqrt(r.m/(r.m+100))*(.5+.5*r.persist)*(1+.1*r.novel)*d.clip(upper=1)).where(r.eligible)
r=r.sort_values(['score','id','metric'],ascending=[False,True,True]).reset_index(drop=True)
r['overall']=r.score.rank(ascending=False,method='first')
r['within']=r.groupby('metric').score.rank(ascending=False,method='first')
r['shortlist']=r.overall<=50
r['mag_rank']=r.delta.abs().where(r.eligible).rank(ascending=False,method='first')
lock=out/'discovery.csv';data=r.to_csv(index=False,float_format='%.9g').encode()
if lock.exists():assert lock.read_bytes()==data
else:lock.write_bytes(data)
print('Locked',hashlib.sha256(data).hexdigest(),len(r),r.eligible.sum(),flush=True)
for suffix,where in [('h','fold>=6'),('f','true')]:
 r=r.merge(stats(where).rename(columns=lambda x:x if x in key else x+suffix),how='left',on=key,validate='1:1')
r=r.merge(ids[['id','srcname','dstname','coach']],on='id')
r['testable']=r.eligible&(r.gh>=3)&(r.essh>=2)&(r.mh>=20)&(r.delta.abs()>1e-10)
for flip in [False,True]:
 count=np.where((r.delta>0)^flip,r.posh,r.negh)
 p=np.where(r.testable,binom.sf(count-1,r.posh+r.negh,.5),1.)
 if flip:r['placebo_q']=by(p)
 else:r['p']=p;r['q']=by(p)
r['same']=(r.deltah*np.sign(r.delta)>0)&r.testable
r['confirmed']=(r.q<=.05)&r.same&(r.deltah.abs()>=1)
r['repeated']=(r.deltah.abs()>=1)&r.same
assert len(r)==23075*5 and r.q.between(0,1).all() and r.p.notna().all()
r['status']=np.select([~r.eligible,~r.testable,r.confirmed,r.repeated,r.same],['low discovery support','no directional test','confirmed','same sign and magnitude floor','same sign only'],default='zero or opposite')
db.register('ranks',r)
q(f"""copy ranks to '{out}/search.parquet' (format parquet);
copy (from ranks order by overall nulls last limit 50) to '{out}/shortlist.csv' (header);
copy (select season,comp,tier,metric,count(*) family,countif(eligible) ranked,countif(testable) tested,countif(repeated) same_margin,countif(confirmed) discoveries from ranks group by all order by all) to '{out}/counts.csv' (header)""")
print(r.status.value_counts(),r.q.min(),r.p.min(),(r.placebo_q<=.05).sum())
print(r.head(50).status.value_counts())
print(r[['srcname','dstname','season','metric','delta','deltah','deltaf','q']].head(7))
