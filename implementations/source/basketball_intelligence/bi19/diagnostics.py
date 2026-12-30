from common import *
import pandas as pd,numpy as np
db=connect()
# matching weights come from the independent role reconstruction
c=pd.read_csv(out/'castle_controls.csv',dtype={'game_id':str});a=pd.read_csv(out/'castle_shots.csv',dtype={'game_id':str})
s=a.merge(c,on=['game_id','control'],validate='many_to_one')
assert len(s)==len(a) and not s.duplicated(['game_id','action_id']).any()
s['credit']=s.description.str.extract(r'\(([^()]+?) \d+ AST\)').fillna('unknown')
assert (s.loc[s.credit=='Wembanyama','arm']==1).all()
s['weighted_per100']=s.w*100*(2*s.arm-1)/332
s['mark']=s.description.str.contains('Dunk',case=False)
print('label mismatch',sum(s.mark!=(s.family==1)))
t=s[s.family==1]
t.to_csv(out/'dunks.csv',index=False)
print(t.groupby(['arm','credit']).agg(n=('w','size'),made=('hit','sum'),contribution=('weighted_per100','sum')).to_string())
print('dunk quick',t.groupby(['quick','arm']).weighted_per100.sum())
print('dunk credit',t[t.credit=='Wembanyama'].weighted_per100.sum())
print('rim excluding dunk',s.query('z==1 and family!=1').weighted_per100.sum())
print('unweighted shots',s.groupby('arm').size())
print('role count',c.groupby(['arm','k']).size())
for name,file,base,cols in [('shoot','losses','pneutral','pvalue pzone pspace pneutral pperson global_only spatial_fit hier'),('network','team_losses','rapm','constant rapm raw pooled placebo')]:
 d=pd.read_csv(out/(file+'.csv'))
 n='b_' if name=='shoot' else 's_'
 def score(x,group):
  g=x.groupby('game_id').sum(numeric_only=True)
  N=g.n.sum()
  rows=[]
  for k in cols.split():
   loss=g[n+k].sum()/N
   delta=loss-g[n+base].sum()/N
   se=np.linalg.norm(g[n+k]-g[n+base]-delta*g.n)/N*np.sqrt(len(g)/(len(g)-1)) if len(g)>1 else np.nan
   rows.append([group,k,N,len(g),loss,delta,se,(g['l_'+k].sum()/N if name=='shoot' else loss**.5)])
  return rows
 rows=[]
 for key,r in d.groupby(['season','comp','tier']):rows+=score(r,'/'.join(map(str,key)))
 r=d.query("season>2015 and comp=='regular_season' and tier=='strict'")
 for key in (['all','cold','new_team'] if name=='shoot' else ['all','covered']):
  u=r if key=='all' else r[r[key]]
  rows+=score(u,key)
 report=pd.DataFrame(rows,columns=['group','model','n','games','loss','delta','paired_se','logloss_or_RMSE'])
 report.to_csv(out/(name+'_summary.csv'),index=False)
 print(report.query("group=='all' or (group in ['new_team','covered'] and model in ['rapm','pooled','hier','pneutral'])").round(7).to_string(index=False))
e=pd.read_csv(out/'edges.csv').query("comp=='regular_season' and tier=='strict'").dropna(subset=['successor'])
print('repeat',len(e),e.B01.corr(e.successor))
for k in ['B01','B01_pooled']:
 print(k,np.sqrt(((e[k]-e.successor)**2).mean()))
print('zero',np.sqrt((e.successor**2).mean()))
