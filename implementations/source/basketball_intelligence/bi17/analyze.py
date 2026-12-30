"""Compute local descriptive rates from frozen game-level counts."""
import csv,sys,os,json,duckdb,numpy as np
from pathlib import Path
import eligibility
os.umask(0o077)
eligibility.verify()
root=Path('../../var/basketball_intelligence/study060-r1')
out=Path(sys.argv[1]);out.mkdir()
q=duckdb.connect(config={'threads':2,'memory_limit':'4GB'}).execute
def csvout(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def support(a,b,g,h,e,f):return min(a,b)>=200 and min(g,h)>=10 and min(e,f)>=8
for k,cut in enumerate((200,200,10,10,8,8)):
 z=[200,200,10,10,8,8];assert support(*z);z[k]=cut-.01;assert not support(*z)
keys='season,team,comp,tier,i,j'
q(f"""create view pairs as from '{root}/pairs*.parquet';
create view flows as from '{root}/flow*.csv';
create table games as select {keys},game_id,
sum(n1)::int n1,sum(n0)::int n0,sum(p1)::int p1,sum(p0)::int p0,sum(s1)::int s1,sum(s0)::int s0,sum(u1)::int u1,sum(u0)::int u0,
sum(if(m>0,n1,0))::int a,sum(if(m>0,n0,0))::int b,sum(m)::int mass,
sum(if(m>0,m*(p1/n1-p0/n0),0)) dp,sum(if(m>0,m*(s1/n1-s0/n0),0)) ds
from (select *,if(k>=1,least(n1,n0),0) m from pairs)
group by all;
create table stats as with agg as (select {keys},sum(n1) n1,sum(n0) n0,sum(p1) p1,sum(p0) p0,sum(s1) s1,sum(s0) s0,sum(u1) u1,sum(u0) u0,
countif(n1>0) g1,countif(n0>0) g0,sum(n1)^2/nullif(sum(n1*n1),0) e1,sum(n0)^2/nullif(sum(n0*n0),0) e0,
sum(a) a,sum(b) b,sum(mass) mass,countif(mass>0) gm,sum(mass)^2/nullif(sum(mass*mass),0) em,sum(dp) dp,sum(ds) ds
from games group by all), eligible as (
select *,coalesce(n1>=200 and n0>=200 and g1>=10 and g0>=10 and e1>=8 and e0>=8,false) raw_ok,
coalesce(a>=200 and b>=200 and gm>=10 and em>=8,false) matched_ok from agg)
select * exclude(dp,ds),if(raw_ok,100*(p1/n1-p0/n0),null) raw01,if(raw_ok,100*(s1/n1-s0/n0),null) raw02,
if(matched_ok,100*dp/mass,null) m01,if(matched_ok,100*ds/mass,null) m02 from eligible;
""")
assert not q('select * from stats where i=j or a>n1 or b>n0 or mass>least(a,b) or em>gm+1e-6 or (not matched_ok and m01 is not null)').fetchone()
assert q('select count(distinct season) from stats').fetchone()[0]==12
q(f"copy (from stats order by {keys}) to '{out}/local.parquet' (format parquet)")
q(f"""copy (select season,comp,tier,total,retained,placed,count(*) candidates,countif(raw_ok) raw_n,countif(matched_ok) matched_n,countif(raw_ok and matched_ok) both_n
from stats join flows using(season,comp,tier) group by all order by all) to '{out}/coverage.csv' (header)""")
names={(int(z['season']),int(z['pid'])):z['player'] for z in csv.DictReader(open(root/'names.csv'))}
sel=q("""with main as (from stats where tier='strict' and comp='regular_season'),
toprow as (select * from main where matched_ok and raw_ok qualify row_number() over(partition by season order by mass desc,team,i,j)=1)
select * from toprow union select * from main where season=2026 and i=1641705 and j in (1642264,1628368,1642844) order by season,i,j""")
rows=[dict(zip([a[0] for a in sel.description],r)) for r in sel.fetchall()]
examples=[]
rng=np.random.default_rng(1701)
for r in rows:
 y,t,i,j=[r[k] for k in ('season','team','i','j')]
 g=np.array(q("select n1,n0,p1,p0,s1,s0,u1,u0,mass,dp,ds from games where comp='regular_season' and tier='strict' and season=? and team=? and i=? and j=? order by game_id",[y,t,i,j]).fetchall(),float)
 for typ in ['raw','matched']:
  if not r[typ+'_ok']:continue
  h=g[g[:,8]>0] if typ=='matched' else g[(g[:,0]+g[:,1])>0]
  draws=rng.multinomial(len(h),np.ones(len(h))/len(h),size=2000)@h
  for m in [0,1]:
   name=('m' if typ=='matched' else 'raw')+'0'+str(m+1)
   k=2+2*m
   with np.errstate(invalid='ignore',divide='ignore'):
    vals=100*(draws[:,9+m]/draws[:,8] if typ=='matched' else draws[:,k]/draws[:,0]-draws[:,k+1]/draws[:,1])
   vals=vals[np.isfinite(vals)]
   lo,hi=np.quantile(vals,[.025,.975]) if len(vals)>=1900 else (None,None)
   item=dict(year=y,team=t,source=names[y,i],recipient=names[y,j],i=i,j=j,mode=typ,metric='B0'+str(1+m),
     on=r['a' if typ=='matched' else 'n1'],off=r['b' if typ=='matched' else 'n0'],mass=r['mass'] if typ=='matched' else '',games=len(h),
     min_ess=r['em'] if typ=='matched' else min(r['e0'],r['e1']),delta=r[name],low=lo,high=hi,failed=2000-len(vals),stress_low='',stress_high='',swap_p='')
   if typ=='raw':
    n,b,p,v=h[:,[0,1,k,k+1]].sum(0);u,w=g[:,6:8].sum(0);cap=[4,2][m]
    item.update(stress_low=100*(p/(n+u)-(v+cap*w)/(b+w)),stress_high=100*((p+cap*u)/(n+u)-v/(b+w)))
   else:
    signed=rng.choice([-1,1],size=(2000,len(h)))@h[:,9+m]
    item['swap_p']=(1+sum(abs(signed)>=abs(h[:,9+m].sum())-1e-10))/2001
   examples.append(item)
csvout('examples.csv',examples)
print('strict regular',q("select season,countif(raw_ok),countif(matched_ok) from stats where tier='strict' and comp='regular_season' group by all order by season").fetchall())
print('focus support',[(r['j'],r['raw_ok'],r['matched_ok'],r['a'],r['b']) for r in rows if r['i']==1641705])
print('example rows',len(examples))
