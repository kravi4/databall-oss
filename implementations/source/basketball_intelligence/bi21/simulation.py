from fit import *
rng=np.random.default_rng(2121)
rows=[]
for metric,rate,prior in zip(metrics,[.008,.012,.015,.003,.05],[.45,.45,.35,.65,.25]):
 for null in [0,1]:
  n=1000;ids=np.repeat(np.arange(n),40);a=np.arange(len(ids))%2
  x=pd.DataFrame(dict(id=ids,arm=a,k=1,i=ids//10,j=ids%100,comp='R',tier='S',n=15,m=15))
  truth=(rng.normal(0,.18,100)[np.arange(n)//10]+rng.normal(0,prior,n))*(1-null)
  mid=rng.normal(0,.65,100)[ids%100]+rng.normal(0,.35,n)[ids]
  mu=rate*15*np.exp(mid+(a-.5)*truth[ids])
  y=rng.negative_binomial(5,5/(5+mu))
  out,_=fit(x,y,prior)
  confident=out.lfsr<=.05
  rows.append([metric,null,((out.theta-truth).abs()<=1.96*out.sigma).mean(),confident.sum(),(truth[confident]*out.theta[confident]<=0).mean(),((out.plus-(truth>0))**2).mean() if not null else np.nan,out.phi.mean()])
save(pd.DataFrame(rows,columns='metric null coverage selected incorrect brier dispersion'.split()),'simulation')
print(pd.read_csv(d/'simulation.csv').to_string(index=False))
