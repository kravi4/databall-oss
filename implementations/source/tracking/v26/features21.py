"""Inputs for cross-fitted weak supervision. No reference data."""
from links import *
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from scipy.special import expit
import itertools

def sequences():
 return json.load(gzip.open('baseline/predictions.json.gz'))['v17']

def tracks(seq):
 return [{n:np.array([x,y]) for n,k,x,y in r['p']} for r in seq]

def fold(u):return ['00215','00225','00425'].index(u[:5])

def timefit(v,s,sigma=.02):
 # strictly increasing piecewise linear anchors, robust innovations and slope shrinkage
 v=np.asarray(v);s=np.asarray(s)
 h=np.diff(v)
 if len(v)<2 or np.any(h<=0):raise ValueError('times')
 def resid(w):
  b=np.diff(w)/h
  return np.r_[(w-s)/sigma,(b-1)/.02,np.diff(b)/.01]
 fit=least_squares(resid,v+np.median(s-v),loss='soft_l1',max_nfev=12)
 return np.r_[fit.x[0],fit.x[0]+np.cumsum(np.clip(np.diff(fit.x)/h,.94,1.06)*h)]

def smooth(obs,seg,weight,reg):
 # Gaussian random walk MAP, reweighted to downweight isolated innovations
 link=np.r_[0,np.diff(seg)==0]*reg
 x=obs.copy()
 for j in range(4):
  a=weight/np.maximum(1,np.linalg.norm(x-obs,axis=1)/.6)
  diag=a+.15+link+np.r_[link[1:],0]
  x=solve_banded((1,1),np.stack([-np.r_[link[1:],0],diag,-link]),a[:,None]*obs)
 return x

def extract(u,r,pr):
 tr=tracks(r);seg=[a['segment'] for a in r]
 f=json.load(gzip.open('measurements/'+u+'.gz'))
 z=np.load('measurements/'+u+'.npz');ix=z['ix'];px=z['px'];q=z['quality']
 cam=np.load('measurements/'+u+'.npy')
 time=np.load('obs/'+u+'.npz')['times']/1000
 nominal=np.arange(100)/5+.1
 nearest=np.abs(time[:,None]-nominal).argmin(0)
 # PTS versus uniform frame index, no external frame clocks
 uniform=nearest*(time[-1]-time[0])/(len(time)-1)+time[0]
 knot=np.r_[np.arange(0,99,10),99]
 fit=np.interp(uniform,uniform[knot],timefit(uniform[knot],time[nearest[knot]]))
 shift=np.clip(nominal-fit,-.04,.04)
 c=smooth(cam[:,2:4],seg,cam[:,4],1.7)
 entries={};gaps={}
 for i,l in enumerate(tr):
  H=pr[i]['H'];ids=np.where((ix[:,0]==i)&(q>.25))[0];cor={}
  if H is not None:
   a=[project(H,p) for p in ix[ids,6:8]];ok=[j for j,v in enumerate(a) if v]
   for j,k,d in match(list(l.values()),[a[o] for o in ok],2.5):
    idx=ids[ok[k]];p=project(H,px[idx])
    if p:
     delta=np.clip(np.subtract(p,a[ok[k]]),-2,2)
     cor[list(l)[j]]=list(delta)+[float(q[idx]),float(ix[idx,8]),d]
  for n,p in l.items():
   def point(j):
    return tr[j].get(n,p) if 0<=j<len(tr) and seg[j]==seg[i] else p
   a=point(i-1);b=point(i+1);v=(b-a)*2.5
   if np.linalg.norm(v)>28:v=v*0
   m=cor.get(n,[0]*5)
   qual=f['quality'][i].get(n,0);conf=f['confidence'][i].get(n,0)
   density=min([math.dist(p,t) for h,t in l.items() if h!=n]+[30])
   feat=[1,*m,*((p-[47,25])/[47,25]),qual,conf,cam[i,4],min(density/10,1),min(math.dist(a,b)/10,1),min(np.linalg.norm(a+b-2*p)/5,1)]
   entries[i,n]=(feat,v*shift[i],.42*c[i],conf,qual)
   if i+1<len(tr) and n not in tr[i+1]:
    j=next((j for j in range(i+2,min(len(tr),i+9)) if n in tr[j]),None)
    if j is None or any(s!=seg[i] for s in seg[i:j+1]):continue
    end=tr[j][n];speed=math.dist(end,p)/(.2*(j-i))
    for t in range(i+1,j):
     a=(t-i)/(j-i);pos=p+(end-p)*a
     gaps[t,n]=([1,(j-i)/8,speed/20,conf,f['confidence'][j].get(n,0),qual,f['quality'][j].get(n,0),min([math.dist(pos,h) for h in tr[t].values()]+[10])/10,cam[t,4]],i,j,a)
 return entries,gaps,f,shift,c

def apply(w,x):return np.asarray(x)@w

def fitlog(x,y):
 w=np.zeros(x.shape[1])
 for _ in range(25):
  p=expit(x@w);v=p*(1-p)
  step=np.linalg.solve((x.T*v)@x+np.eye(len(w))*2,x.T@(p-y)+2*w)
  w-=step
  if np.linalg.norm(step)<1e-7:break
 return w
