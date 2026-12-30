from robust23 import *
from scipy.optimize import least_squares
def empirical():
 d=np.load('weights/examples.npz');e=np.load('weights/residuals.npz')
 idx=np.flatnonzero(d['split']=='test');X=d['x'][idx];Y=d['y'][idx]
 rng=np.random.default_rng(23);table=[]
 for j in range(3):
  # Cross-domain residual draws independent of optical targets. No inference use.
  r=e['xy'][e['group']!=j];A,B=r[rng.integers(len(r),size=(2,len(idx)))]
  u=X[:,9:10];dx=A*(1-u)+B*u
  x=X.copy();x[:,:2]+=dx/[47,25];x[:,2:4]+=(B-A)/(200*x[:,8:9])
  z=x[:,10:].reshape(-1,9,6);z[:,:,:2]-=A[:,None]/30;z[:,:,2:4]-=B[:,None]/30
  for name,model,file in [('linear',None,None),('v22',Graph(),'graph1'),('v23',Robust(),'robust')]:
   y=Y-dx
   if model:
    model.load_state_dict(torch.load('weights/'+file+'.pt',weights_only=True))
    with torch.no_grad():
     m,s,p=model(torch.tensor(x).float());y=y-(m*p.exp()[:,:,None]).sum(1).numpy()
   a=np.linalg.norm(y,axis=1)
   table.append(dict(held=j,model=name,draws=len(a),mae=a.mean(),hit=(a<=5).mean(),p95=np.quantile(a,.95)))
 dump('empirical',table)
def clockfit(x,y):
 if len(x)<2 or np.any(np.diff(x)<=0):raise ValueError('event order')
 def obj(z):return np.r_[(z[0]+x*z[1]-y)/.04,(z[1]-1)/.002]
 return least_squares(obj,[np.median(y-x),1],bounds=([-3,.98],[3,1.02]),loss='soft_l1').x
def timing():
 rng=np.random.default_rng(23);out=[]
 for offset in [-1000,-400,-200,-100,-40,40,100,200,400,1000]:
  for missing in [0,.5]:
   errs=[]
   for _ in range(100):
    x=np.sort(rng.choice(np.arange(20),int(16*(1-missing)),False));y=x*1.001+offset/1000+rng.normal(0,.02,len(x));y[0]+=1
    a,b=clockfit(x,y);errs.append(abs((a+10*(b-1.001))*1000-offset))
   out.append(dict(shift=offset,missing=missing,median=np.median(errs),p95=np.quantile(errs,.95)))
 dump('clock_stress',out)
def transfer():
 import csv
 r=list(csv.DictReader(open('results/real23.csv')))
 p=np.array([float(a['prob']) for a in r]);g=np.array([a['clip'][:10] for a in r]);out=[];costs=[]
 rng=np.random.default_rng(23)
 for model in ['linear','velocity','cubic','v22','v23']:
  d=np.array([float(a[model]) for a in r]);base=np.array([float(a['linear']) for a in r]);diff=d-base
  z=np.array([[diff[g==a].sum(),sum(g==a)] for a in sorted(set(g))]);b=z[rng.integers(len(z),size=(10000,len(z)))].sum(1)
  lo,hi=np.quantile(b[:,0]/b[:,1],[.025,.975])
  out.append(dict(model=model,n=len(d),mae=d.mean(),rmse=np.mean(d*d)**.5,p95=np.quantile(d,.95),hits=sum(d<=5),low=lo,high=hi))
 for cost in [1,2,4,10]:
  keep=p>cost/(cost+1);h=(d<=5)&keep
  costs.append(dict(cost=cost,issued=keep.sum(),correct=h.sum(),utility=h.sum()-cost*(keep.sum()-h.sum()),brier=np.mean((p-(d<=5))**2)))
 dump('transfer',out);dump('utility',costs)
if __name__=='__main__':empirical();timing();transfer()
