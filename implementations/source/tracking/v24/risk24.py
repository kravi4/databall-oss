import csv,json,numpy as np
from scipy.special import expit
def dump(k,q):
 with open('results/'+k+'.csv','w') as f:
  w=csv.DictWriter(f,q[0]);w.writeheader();w.writerows(q)
m=json.load(open('manifests/y1.json'));z=np.load('results/pixels1.npz')['output'].astype(float)[:,:48];q=z.reshape(len(z),48,-1).argmax(2);p=np.stack([(q%56+.5)/56,(q//56+.5)/32],axis=2)
y=np.array([a for s,x,a,k in m]);test=np.array([s=='test' for s,*_ in m]);cal=np.array([s=='cal' for s,*_ in m]);a=y[:,:,:2];valid=y[:,:,2]==2
conf=expit(z.max((2,3)));o=[]
for frac in [0,.25,.5,.75,.9]:
 cutoff=np.quantile(conf[cal],frac);mask=(conf>=cutoff)&test[:,None];d=np.linalg.norm(a-p,axis=2)[mask&valid]
 o.append(dict(quantile=frac,cutoff=cutoff,issued=mask.sum(),visible=len(d),hits=(d<=.05).sum(),median=np.median(d),p90=np.quantile(d,.9),conditional=(d<=.05).mean(),precision=(d<=.05).sum()/max(1,mask.sum())))
dump('selective',o)
g,x,y,j,k=zip(*json.load(open('audit/screens.json')));g=np.array(g);x=np.array(x)[np.arange(len(g)),j];y=np.array(y);k=np.array(k)
rng=np.random.default_rng(24);o=[]
for sigma in [0,1,2,5,10]:
 a=[]
 for i in range(100):
  d=y+rng.normal(0,sigma,y.shape)-(x+rng.normal(0,sigma,x.shape))[:,None]
  a.append((np.sum(d*d,axis=2).argmin(1)==k))
 h=np.mean(a,0);b=np.array([h[g==s].mean() for s in np.unique(g)])
 lo,hi=np.quantile(rng.choice(b,(10000,len(b))).mean(1),[.025,.975])
 o.append(dict(sigma=sigma,events=len(h),event_rate=h.mean(),game_rate=b.mean(),low=lo,high=hi))
dump('screen24',o)
