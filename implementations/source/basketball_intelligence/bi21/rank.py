from base import *
from scipy.special import ndtr
x=pd.read_csv(v/'discovery.csv').merge(pd.read_csv(d/'posterior.csv'),on=['id','metric'],how='left',validate='1:1')
assert len(x)==115375
x['practical']=ndtr((x.theta*np.sign(x.delta)-2*np.arcsinh(.5/x.scale))/x.sigma)
x['novelty']=1/np.sqrt(1+x.m*x.scale/100)
x['utility']=x.practical*x.novelty
ok=x.eligible&x.delta.abs().gt(1e-10)&x.nb.notna()
r=x[ok].sort_values(['utility','id','metric'],ascending=[False,True,True]).copy()
assert r.utility.notna().all()
r['global_nb']=np.arange(1,len(r)+1)
r['bare']=r.practical.rank(method='first',ascending=False)
r['channel']=r.groupby('metric').cumcount()+1
r['balanced']=r.channel.rank(method='first')
r['adaptive']=(r.channel/np.sqrt(r.groupby('metric').id.transform('size'))).rank(method='first')
r['front']=r.practical.gt(r.groupby('metric').practical.cummax().groupby(r.metric).shift().fillna(-1))
# Exact two-objective non-dominance within channel
p=r.sort_values(['novelty','practical'],ascending=False)
r['front']=p.practical.gt(p.groupby('metric').practical.cummax().groupby(p.metric).shift().fillna(-1))
for k in ['balanced','adaptive','bare','global_nb']:
 assert sorted(r[k])==list(range(1,len(r)+1))
save(r,'locked')
