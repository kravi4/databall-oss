from common import *
import pandas as pd,numpy as np
db=connect()
a=pd.read_csv(out/'castle_shots.csv',dtype={'game_id':str})
c=pd.read_csv(out/'castle_controls.csv',dtype={'game_id':str})
b=db.execute(f"""select game_id,action_id,v*hier new_model,v*spatial_fit new_spatial from '{out}/shot2026.parquet' where j=1642264""").df()
s=a.merge(c,on=['game_id','control'],validate='many_to_one').merge(b,on=['game_id','action_id'],validate='one_to_one')
assert len(s)==len(a)==277 and set(c.arm)=={0,1}
s['neutral']=s.v*s.pneutral
s['rim_fg']=(s.z==1).astype(float)
s['dunk_fg']=(s.family==1).astype(float)
s['eight']=s.credit if 'credit' in s else s.description.str.contains('Wembanyama',na=False)&s.family.eq(1)
s['contribution']=s.w*(2*s.arm-1)*100/332
for k in ['neutral','new_model','new_spatial','rim_fg','dunk_fg']:
 s[k+'_per100']=s[k]*s.contribution
s.to_csv(out/'castle_trace.csv',index=False)
for name,r in [('all',s),('no dunk',s.query('family!=1')),('without eight',s[~s.eight])]:
 print(name)
 for k in ['neutral','new_model','new_spatial']:
  x=(r[k]*r.w).groupby(r.arm).sum()/r.groupby('arm').w.sum()
  print(k,x[1]-x[0])
assert len(s[s.eight])==8
# Falsifications and independent rate audit
g=c.groupby('arm').w.sum()
for metric,mark in [('rim','rim_fg'),('dunk','dunk_fg')]:
 x=(s[mark]*s.w).groupby(s.arm).sum()/g*100
 np.testing.assert_allclose(x.values,pd.read_csv(out/'castle.csv',index_col=0).loc[metric,['off','on']].values)
 assert np.isclose(x[0]-x[1],-s[mark+'_per100'].sum())
assert len(c)==1446 and np.isclose(c.rim_contribution.sum(),1.8106,atol=.0001)
assert c.groupby(['game_id','k','arm']).w.sum().unstack().diff(axis=1)[1].abs().max()<1e-8
print('disjoint geometry flags and ablation, arm reversal and game-role balance')
print('tight support')
print(db.execute(f"select mode,mass0,mass1,controls0,controls1,supported from '{parentdir}/comparisons.csv' where id=49781").fetchall())
print(db.execute(f"select count(*),max(mass),max(ngame) from '{parentdir}/swap2026.parquet' where id=49781").fetchall())
