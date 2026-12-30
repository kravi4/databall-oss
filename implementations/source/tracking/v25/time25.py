from links import *
from scipy.optimize import least_squares
from verify20 import rows
def align(t,y):
 t=np.asarray(t);y=np.asarray(y);mid=t.mean()
 def residual(a):return np.r_[a[0]+a[1]*(t-mid)-y,(a[1]-1)*.1]
 a=least_squares(residual,[np.median(y),1],bounds=([-np.inf,.95],[np.inf,1.05]),loss='soft_l1',f_scale=.05).x
 return a[0]-a[1]*mid,a[1]
def run():
 rng=np.random.default_rng(25);out=[]
 for drop in [0,.25,.5]:
  for drift in [.98,1,1.02]:
   err=[]
   for k in range(100):
    t=np.arange(0,20,.5);d=drift*t+rng.uniform(-1,1);y=d+rng.normal(0,.04,len(t));y[::8]+=.7
    train=(np.arange(len(t))%3!=0)&(rng.random(len(t))>=drop)
    b,m=align(t[train],y[train]);err.extend(abs(b+m*t[::3]-d[::3]))
   out.append(dict(drop=drop,rate=drift,median=np.median(err),p95=np.quantile(err,.95)))
 dump('synthetic_time',out)
 obs=defaultdict(list);calls=[]
 for a in rows('clocks'):
  if a['raw']:obs[a['clip']].append((float(a['ms'])/1000,float(a['raw'])))
 for u,L in obs.items():
  for i,(x,y) in enumerate(L):
   if i%3:continue
   S=[(v,w) for j,(v,w) in enumerate(L) if j%3 and abs(x-v)<=6]
   if len(S)<2:continue
   t,z=np.array(S).T;t=t-x
   b,m=align(t,-z)
   flat=np.median(z)
   guess=-b if np.median(abs(b+m*t+z))<=np.median(abs(flat-z)) else flat
   calls.append(dict(clip=u,t=x,robust=max(0,abs(guess-y)-.5),nearest=max(0,abs(z[np.argmin(abs(t))]-y)-.5)))
 dump('time25',calls)
if __name__=='__main__':run()
