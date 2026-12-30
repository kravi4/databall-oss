from base import *
from scipy.special import ndtr
rng=np.random.default_rng(2121)
r=q(f"from '{v}/search.parquet' order by id,metric").df()
key=['id','metric']
l=pd.read_csv(d/'locked.csv')
x=r.merge(l[key+['balanced','adaptive','global_nb','bare','front','practical','novelty','channel']],on=key,how='left').merge(pd.read_csv(d/'posterior.csv'),on=key,how='left')
assert len(x)==len(r) and x.q.min()>.05
x['hit']=(x.testable&(x.deltah*np.sign(x.delta)>=1)).astype(int)
x['flip']=(x.testable&(x.deltah*np.sign(x.delta)<=-1)).astype(int)
res=[];draw=rng.multinomial(12,np.ones(12)/12,10000)
def count(g):return g.groupby('season').hit.agg(['size','sum']).reindex(range(2015,2027),fill_value=0)
def boot(g):
 c=count(g);return (draw@c['sum'])/np.maximum(1,draw@c['size'])
for n in [10,50,100,500]:
 ref=boot(x.nsmallest(n,'overall'))
 for method in ['overall','mag_rank','bare','global_nb','balanced','adaptive']:
  g=x.nsmallest(n,method);p=g.metric.value_counts(normalize=True)
  w=1/np.log2(2+np.arange(n))
  res.append([n,method,len(p),p.max(),np.exp(-np.sum(p*np.log(p))),g.hit.sum(),g.flip.sum(),g.hit.mean(),w@g.hit/w.sum(),*np.quantile(boot(g)-ref,[.025,.975])])
a=pd.DataFrame(res,columns='k method breadth maxshare effective hits reverse precision ndcg lo hi'.split())
save(a,'retrieval');print(a[a.k==50].to_string(index=False))
g=x[x.adaptive<=500]
save(g.groupby(['season','tier','comp','metric']).agg(n=('hit','size'),hits=('hit','sum'),flips=('flip','sum')).reset_index(),'annual')
z=x[x.eligible&x.nb.notna()&(x.gh>=3)&(x.essh>=2)&(x.mh>=20)].copy()
z['pool']=z.delta*z.m/(z.m+500)
z['zero']=0.
z['signprob']=np.where(z.delta>0,z.plus,1-z.plus)
z['agree']=(z.delta*z.deltah>0).astype(int)
z['predict_sd']=np.sqrt(z.sd**2+z.seh**2)
z['cover']=abs(z.nb-z.deltah)<1.96*z.predict_sd
z['brier']=(z.signprob-z.agree)**2
g=z[(z.deltah.abs()>1e-9)&(z.delta.abs()>1e-9)]
save(g.groupby(['metric',pd.cut(g.signprob,np.linspace(0,1,11)).rename('bin')],observed=True).agg(n=('id','size'),prob=('signprob','mean'),observed=('agree','mean'),brier=('brier','mean')).reset_index(),'calibration')
loss=[]
def score(g,tag,y,cases):
 for k in cases:
  err=(g[y]-g[k])**2
  loss.append([tag,len(g),k,np.sqrt(err.mean()),np.sqrt(np.average(err,weights=g.m)),(err-g[y]**2).mean()])
for k,g in [('all',z),*z.groupby('metric'),*z.groupby('season'),*z.groupby('tier')]:
 score(g,str(k),'deltah',['zero','delta','pool','nb'])
x['zero']=0.
f=pd.read_csv(v/'transfer.csv').merge(x[['id','metric','nb','m','delta','zero']],left_on=['id_before','metric'],right_on=key).dropna(subset=['nb'])
for k,g in [('transfer',f),*[(field+str(k),g) for field in ['moved','role_changed'] for k,g in f.groupby(field)]]:
 score(g,'next_'+str(k),'deltaf_after',['zero','delta','nb','pool_before','deltaf_before'])
save(f,'transport')
save(pd.DataFrame(loss,columns='group n model rmse weighted mse_vs_zero'.split()),'loss')
print('coverage',z.cover.mean(),'directional brier',z[z.deltah*z.delta!=0].brier.mean())
save(x.sort_values(['adaptive','id','metric']),'investigations')
print(x.nsmallest(6,'adaptive')[['srcname','dstname','metric','season','delta','deltah']])
